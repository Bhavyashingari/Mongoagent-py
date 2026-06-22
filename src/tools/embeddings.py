import os
import voyageai 

EMBEDDING_MODEL = "voyage-3.5-lite"
EMBEDDING_DIMENSION = 1024


_client: voyageai.AsyncClient | None = None

def get_client() -> voyageai.AsyncClient:
    global _client
    if _client is None:
        if not os.environ.get("VOYAGEAI_API_KEY"):
            raise RuntimeError("VOYAGEAI_API_KEY environment variable is not set.")
        _client = voyageai.AsyncClient(api_key=os.environ["VOYAGEAI_API_KEY"])
    return _client

async def embed_text(text: str, *, input_type:str | None = None) -> list[float]:
    """Return a 1024 dimension embedding for the given text.
    
    Pass input_type="query" to get an embedding optimized for search queries, or "document" for documents.
    """
    client = get_client()
    embedding = await client.embed(
        model=EMBEDDING_MODEL,
        texts=[text],
        input_type=input_type,
    )
    return embedding.embeddings[0]

async def embed_texts(
    texts: list[str], *, input_type: str | None = None
) -> list[list[float]]:
    """Batch-embed a list of texts (one HTTP round-trip)."""
    client = get_client()
    embedding = await client.embed(texts=texts, model=EMBEDDING_MODEL, input_type=input_type)
    return embedding.embeddings

