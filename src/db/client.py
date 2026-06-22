import os
from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase


DEFAULT_DB_NAME = "agent_db"
_client: AsyncMongoClient | None = None


def get_mongo_client() -> AsyncMongoClient:
    global _client
    if _client is None:
        uri = os.environ.get("MONGODB_URI")
        if not uri:
            raise RuntimeError("MONGODB_URI environment variable is not set.")
        _client = AsyncMongoClient(os.environ["MONGODB_URI"])
    return _client

async def get_db(db_name:str | None = None) -> AsyncDatabase:
    client = get_mongo_client()
    return client[db_name or os.getenv("MONGODB_DB_NAME", DEFAULT_DB_NAME)]

async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None