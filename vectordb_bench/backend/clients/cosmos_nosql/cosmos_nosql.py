import asyncio
import logging
from contextlib import contextmanager

from azure.cosmos import CosmosClient, PartitionKey, exceptions
from azure.cosmos.aio import CosmosClient as AsyncCosmosClient

from ..api import VectorDB
from .config import CosmosNoSQLIndexConfig

log = logging.getLogger(__name__)

# Max items per upsert batch sent to the async pipeline
_ASYNC_SUB_BATCH = 100


class CosmosNoSQL(VectorDB):
    """Azure Cosmos DB for NoSQL vector search plugin."""

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: CosmosNoSQLIndexConfig,
        collection_name: str = "vdb_bench_collection",
        drop_old: bool = False,
        **kwargs,
    ):
        self.dim = dim
        self.db_config = db_config
        self.case_config = db_case_config
        self.collection_name = collection_name

        index_params = self.case_config.index_param()
        self.index_type = index_params["index_type"]
        self.distance_function = index_params["distance_function"]
        self.insert_concurrency = index_params["insert_concurrency"]

        self._vector_embedding_policy = {
            "vectorEmbeddings": [
                {
                    "path": "/vector",
                    "dataType": "float32",
                    "distanceFunction": self.distance_function,
                    "dimensions": dim,
                }
            ]
        }

        self._indexing_policy = {
            "indexingMode": "consistent",
            "automatic": True,
            "includedPaths": [{"path": "/*"}],
            "excludedPaths": [
                {"path": '/"_etag"/?'},
                {"path": "/vector/*"},
            ],
            "vectorIndexes": [
                {"path": "/vector", "type": self.index_type}
            ],
        }

        conn_str = self.db_config["connection_string"]
        db_name = self.db_config["database"]

        if drop_old:
            client = CosmosClient.from_connection_string(conn_str)
            try:
                db = client.create_database_if_not_exists(id=db_name)
                try:
                    db.delete_container(self.collection_name)
                    log.info(f"Dropped existing container: {self.collection_name}")
                except exceptions.CosmosResourceNotFoundError:
                    pass
                db.create_container(
                    id=self.collection_name,
                    partition_key=PartitionKey(path="/id"),
                    indexing_policy=self._indexing_policy,
                    vector_embedding_policy=self._vector_embedding_policy,
                )
                log.info(f"Created container: {self.collection_name} with {self.index_type} index")
            finally:
                client.close()

        self._client = None
        self._container = None

    @contextmanager
    def init(self):
        conn_str = self.db_config["connection_string"]
        db_name = self.db_config["database"]
        try:
            self._client = CosmosClient.from_connection_string(conn_str)
            db = self._client.get_database_client(db_name)
            self._container = db.get_container_client(self.collection_name)
            yield
        finally:
            if self._client is not None:
                self._client.close()
                self._client = None
                self._container = None

    def need_normalize_cosine(self) -> bool:
        return False

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        **kwargs,
    ) -> tuple[int, Exception | None]:
        items = [
            {"id": str(meta_id), "metadata_id": meta_id, "vector": emb}
            for meta_id, emb in zip(metadata, embeddings, strict=False)
        ]
        try:
            asyncio.run(self._async_bulk_insert(items))
        except Exception as e:
            log.warning(f"Bulk insert failed: {e}")
            return 0, e
        return len(items), None

    async def _async_bulk_insert(self, items: list[dict]) -> None:
        conn_str = self.db_config["connection_string"]
        db_name = self.db_config["database"]

        async with AsyncCosmosClient.from_connection_string(conn_str) as client:
            db = client.get_database_client(db_name)
            container = db.get_container_client(self.collection_name)
            sem = asyncio.Semaphore(self.insert_concurrency)

            async def _throttled_upsert(item: dict) -> None:
                async with sem:
                    await container.upsert_item(item)

            for batch_start in range(0, len(items), _ASYNC_SUB_BATCH):
                batch = items[batch_start : batch_start + _ASYNC_SUB_BATCH]
                await asyncio.gather(*[_throttled_upsert(item) for item in batch])

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        filters: dict | None = None,
        **kwargs,
    ) -> list[int]:
        sql = (
            "SELECT TOP @k c.metadata_id "
            "FROM c "
            "ORDER BY VectorDistance(c.vector, @embedding)"
        )
        params = [
            {"name": "@k", "value": k},
            {"name": "@embedding", "value": query},
        ]
        results = list(
            self._container.query_items(
                query=sql,
                parameters=params,
                enable_cross_partition_query=True,
            )
        )
        return [item["metadata_id"] for item in results]

    def optimize(self, data_size: int | None = None) -> None:
        log.info("Cosmos DB NoSQL vector indexes are managed automatically; no explicit optimize needed.")
