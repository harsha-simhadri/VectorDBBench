from enum import Enum

from pydantic import BaseModel, SecretStr

from ..api import DBCaseConfig, DBConfig, MetricType


class CosmosNoSQLIndexType(str, Enum):
    """Cosmos DB NoSQL vector index types."""

    FLAT = "flat"
    QUANTIZED_FLAT = "quantizedFlat"
    DISKANN = "diskANN"


class CosmosNoSQLConfig(DBConfig, BaseModel):
    connection_string: SecretStr = SecretStr("")
    database: str = "vdb_bench"

    def to_dict(self) -> dict:
        return {
            "connection_string": self.connection_string.get_secret_value(),
            "database": self.database,
        }


class CosmosNoSQLIndexConfig(BaseModel, DBCaseConfig):
    index_type: CosmosNoSQLIndexType = CosmosNoSQLIndexType.DISKANN
    metric_type: MetricType = MetricType.COSINE
    insert_concurrency: int = 50

    def _parse_distance_function(self) -> str:
        if self.metric_type == MetricType.L2:
            return "euclidean"
        if self.metric_type in (MetricType.IP, MetricType.DP):
            return "dotproduct"
        return "cosine"

    def index_param(self) -> dict:
        return {
            "index_type": self.index_type.value,
            "distance_function": self._parse_distance_function(),
            "insert_concurrency": self.insert_concurrency,
        }

    def search_param(self) -> dict:
        return {}
