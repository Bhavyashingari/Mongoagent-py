from datetime import datetime, timezone
from pymongo.asynchronous.database import AsyncDatabase
from tools.embeddings import embed_text

def _now() -> datetime:
    return datetime.now(timezone.utc)

def _scope(user_id: str, tenant_id: str) -> dict:
    return {"user_id": user_id, "tenant_id": tenant_id}

async def remember(db:AsyncDatabase, user_id:str, tenant_id:str, memory_type:str, content:str) -> str:
    """store or replace the value stored under (user_id, tenant_id, memory_type)
    

    The embedding joins the label and the content so short-value slots
    ("name": "Bhavya") stay semantically findable from natural-language
    queries ("what's the user's name?").
    """

    embedding = await embed_text(f"{memory_type}: {content}", input_type="document")
    now = _now()
    await db.memories.update_one(
        {**_scope(user_id, tenant_id), "memory_type": memory_type},
        {
            "$set": {
                "content" : content,
                "embedding": embedding,
                "updated_at": now,
            },
            "$setOnInsert": {
                "created_at": now,
            }
        },
        upsert=True,
    )

    return f"Remembered {memory_type} : {content}"


async def recall(
        db: AsyncDatabase, user_id: str, tenant_id: str, memory_type: str
) -> str:
    """recall the value stored under (user_id, tenant_id, memory_type)"""
    memory = await db.memories.find_one({**_scope(user_id, tenant_id), "memory_type": memory_type})
    return memory["content"] if memory else "No memory found"

async def forget(db: AsyncDatabase, user_id: str, tenant_id: str, memory_type: str) -> str:
    """forget the value stored under (user_id, tenant_id, memory_type)"""
    await db.memories.delete_one({**_scope(user_id, tenant_id), "memory_type": memory_type})
    return f"Forgot {memory_type}"

async def list_memories(
    db: AsyncDatabase, user_id: str, tenant_id: str
) -> list[dict]:
    """Return every slot stored for this (user_id, tenant_id), newest first."""
    cursor = db.memories.find(
        _scope(user_id, tenant_id),
        projection={"_id": 0, "memory_type": 1, "content": 1, "updated_at": 1},
        sort=[("updated_at", -1)],
    )
    return await cursor.to_list(length=None)

async def search_memory(
    db: AsyncDatabase,
    user_id: str,
    tenant_id: str,
    query: str,
    limit: int = 5,
) -> list[dict]:
    """Hybrid vector + text search over the user's memories.

    Uses `$rankFusion` (MongoDB 8.0+) to combine cosine similarity on the
    content embedding with lexical fuzzy matching on `memory_type` and
    `content`. The vector branch carries semantic intent; the text branch
    catches literal label hits like "what's my user_name?" that pure vector
    search can miss on short values. Returns `{memory_type, content}` pairs
    so callers can look the result up by exact label via `recall`.
    """
    query_embedding = await embed_text(query, input_type="query")
    scope = _scope(user_id, tenant_id)
    pipeline = [
        {
            "$rankFusion": {
                "input": {
                    "pipelines": {
                        "vectorSearch": [
                            {
                                "$vectorSearch": {
                                    "index": "memories_embedding_index",
                                    "path": "embedding",
                                    "queryVector": query_embedding,
                                    "numCandidates": 100,
                                    "limit": 30,
                                    "filter": scope,
                                }
                            }
                        ],
                        "textSearch": [
                            {
                                "$search": {
                                    "index": "memories_text_index",
                                    "compound": {
                                        "should": [
                                            {
                                                "text": {
                                                    "query": query,
                                                    "path": "memory_type",
                                                    "fuzzy": {},
                                                }
                                            },
                                            {
                                                "text": {
                                                    "query": query,
                                                    "path": "content",
                                                    "fuzzy": {},
                                                }
                                            },
                                        ]
                                    },
                                }
                            },
                            {"$match": scope},
                            {"$limit": 30},
                        ],
                    }
                },
                "combination": {
                    "weights": {"vectorSearch": 0.7, "textSearch": 0.3}
                },
            }
        },
        {"$limit": limit},
        {"$project": {"_id": 0, "memory_type": 1, "content": 1}},
    ]
    cursor = await db.memories.aggregate(pipeline)
    return await cursor.to_list(length=limit)