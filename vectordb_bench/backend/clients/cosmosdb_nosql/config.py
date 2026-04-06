import logging

from pydantic import SecretStr

from vectordb_bench.backend.clients.api import DBCaseConfig, DBConfig, IndexType, MetricType
from vectordb_bench.base import BaseModel

log = logging.getLogger(__name__)


class CosmosDBNoSQLConfig(DBConfig):
    endpoint: str
    key: SecretStr
    database_name: str = "vectorbench"

    def to_dict(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "key": self.key.get_secret_value(),
            "database_name": self.database_name,
        }


class CosmosDBNoSQLIndexConfig(BaseModel, DBCaseConfig):
    index: IndexType = IndexType.DISKANN
    metric_type: MetricType = MetricType.COSINE

    def index_param(self) -> dict:
        return {
            "index_type": "diskANN",
            "metric_type": self._distance_function(),
        }

    def search_param(self) -> dict:
        return {
            "metric_type": self._distance_function(),
        }

    def _distance_function(self) -> str:
        mapping = {
            MetricType.COSINE: "cosine",
            MetricType.L2: "euclidean",
            MetricType.IP: "dotproduct",
        }
        return mapping.get(self.metric_type, "cosine")
