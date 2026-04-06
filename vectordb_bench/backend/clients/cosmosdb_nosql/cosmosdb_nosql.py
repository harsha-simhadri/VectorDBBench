import logging
from contextlib import contextmanager

import requests

from vectordb_bench.backend.clients.api import DBCaseConfig, VectorDB

from .dotnet_bridge import CosmosDBBridge

log = logging.getLogger(__name__)


class CosmosDBNoSQL(VectorDB):
    """Cosmos DB NoSQL vector search client.

    Delegates all operations to a .NET bridge server for maximum QPS
    via Direct mode (TCP) connections and async concurrency.
    """

    thread_safe = True

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: DBCaseConfig | None,
        collection_name: str = "VectorDBBench",
        drop_old: bool = False,
        **kwargs,
    ) -> None:
        self.dim = dim
        self.db_config = db_config
        self.db_case_config = db_case_config
        self.collection_name = collection_name
        self.drop_old = drop_old

        self._endpoint = db_config["endpoint"]
        self._key = db_config["key"]
        self._database_name = db_config.get("database_name", "vectorbench")
        self._distance_function = "cosine"
        if db_case_config is not None:
            idx_params = db_case_config.index_param()
            self._distance_function = idx_params.get("metric_type", "cosine")

        self._base_url: str | None = None

    @contextmanager
    def init(self):
        """Start or connect to the .NET bridge server, initialize Cosmos DB resources."""
        bridge = CosmosDBBridge.get_or_create()
        self._base_url = bridge.base_url

        # If another process already connected with same params, the server reuses the client
        connect_payload = {
            "endpoint": self._endpoint,
            "key": self._key,
            "databaseName": self._database_name,
            "containerName": self.collection_name,
            "dimensions": self.dim,
            "distanceFunction": self._distance_function,
        }

        if self.drop_old:
            self._do_drop()

        resp = requests.post(f"{self._base_url}/api/connect", json=connect_payload, timeout=60)
        resp.raise_for_status()

        try:
            yield
        finally:
            self._base_url = None

    def _do_drop(self):
        payload = {
            "databaseName": self._database_name,
            "containerName": self.collection_name,
        }
        try:
            # Need to connect first to be able to drop
            connect_payload = {
                "endpoint": self._endpoint,
                "key": self._key,
                "databaseName": self._database_name,
                "containerName": self.collection_name,
                "dimensions": self.dim,
                "distanceFunction": self._distance_function,
            }
            requests.post(f"{self._base_url}/api/connect", json=connect_payload, timeout=60)
            resp = requests.post(f"{self._base_url}/api/drop", json=payload, timeout=120)
            resp.raise_for_status()
            log.info(f"Dropped container {self.collection_name}")
        except Exception as e:
            log.warning(f"Failed to drop container: {e}")

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        if self._base_url is None:
            msg = "Not initialized. Call init() first."
            raise RuntimeError(msg)

        items = [
            {
                "id": str(metadata[i]),
                "embedding": embeddings[i],
                "metadata": metadata[i],
            }
            for i in range(len(embeddings))
        ]

        payload = {
            "databaseName": self._database_name,
            "containerName": self.collection_name,
            "items": items,
        }

        try:
            resp = requests.post(f"{self._base_url}/api/insert", json=payload, timeout=300)
            resp.raise_for_status()
            return len(embeddings), None
        except Exception as e:
            log.warning(f"Insert failed: {e}")
            return 0, e

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
    ) -> list[int]:
        if self._base_url is None:
            msg = "Not initialized. Call init() first."
            raise RuntimeError(msg)

        payload = {
            "databaseName": self._database_name,
            "containerName": self.collection_name,
            "queryVector": query,
            "k": k,
        }

        resp = requests.post(f"{self._base_url}/api/search", json=payload, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        return result.get("ids", [])

    def optimize(self, data_size: int | None = None):
        if self._base_url is None:
            msg = "Not initialized. Call init() first."
            raise RuntimeError(msg)

        payload = {
            "databaseName": self._database_name,
            "containerName": self.collection_name,
        }

        resp = requests.post(f"{self._base_url}/api/optimize", json=payload, timeout=600)
        resp.raise_for_status()

    def need_normalize_cosine(self) -> bool:
        return False
