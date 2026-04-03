from typing import Annotated, TypedDict, Unpack

import click
from pydantic import SecretStr

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from .config import CosmosNoSQLIndexConfig, CosmosNoSQLIndexType


class CosmosNoSQLTypedDict(TypedDict):
    connection_string: Annotated[
        str,
        click.option(
            "--connection-string",
            type=str,
            help="Cosmos DB connection string",
            required=True,
        ),
    ]
    database: Annotated[
        str,
        click.option(
            "--database",
            type=str,
            default="vdb_bench",
            show_default=True,
            help="Cosmos DB database name",
        ),
    ]
    version: Annotated[
        str,
        click.option("--version", type=str, help="Database version", default="", show_default=True),
    ]
    note: Annotated[
        str,
        click.option("--note", type=str, help="Additional notes", default="", show_default=True),
    ]
    index_type: Annotated[
        str,
        click.option(
            "--index-type",
            type=click.Choice([t.value for t in CosmosNoSQLIndexType]),
            default=CosmosNoSQLIndexType.DISKANN.value,
            show_default=True,
            help="Vector index type",
        ),
    ]
    insert_concurrency: Annotated[
        int,
        click.option(
            "--insert-concurrency",
            type=int,
            default=50,
            show_default=True,
            help="Number of concurrent async upsert operations per batch",
        ),
    ]


class CosmosNoSQLDiskANNTypedDict(CommonTypedDict, CosmosNoSQLTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(CosmosNoSQLDiskANNTypedDict)
def CosmosNoSQL(**parameters: Unpack[CosmosNoSQLDiskANNTypedDict]):
    from .config import CosmosNoSQLConfig

    run(
        db=DB.CosmosNoSQL,
        db_config=CosmosNoSQLConfig(
            db_label=parameters["db_label"],
            version=parameters["version"],
            note=parameters["note"],
            connection_string=SecretStr(parameters["connection_string"]),
            database=parameters["database"],
        ),
        db_case_config=CosmosNoSQLIndexConfig(
            index_type=CosmosNoSQLIndexType(parameters["index_type"]),
            insert_concurrency=parameters["insert_concurrency"],
        ),
        **parameters,
    )
