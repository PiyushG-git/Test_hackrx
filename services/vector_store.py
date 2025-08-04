# services/vector_store.py
import os
import asyncio
from pinecone import Pinecone
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config.settings import settings

# --- Lazy Loading for Embedding Model ---
# This is a critical optimization. The model is only loaded into memory
# when it's first needed, not when the server starts. This makes
# "cold starts" on Render much faster.
_embedding_model = None

def get_embedding_model():
    """Lazily loads and returns the SentenceTransformer model."""
    global _embedding_model
    if _embedding_model is None:
        print("🔄 Loading SentenceTransformer model for the first time...")
        try:
            from sentence_transformers import SentenceTransformer
            # Using device='cpu' is safer for generic deployment environments like Render
            _embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device='cpu')
            print("✅ SentenceTransformer model loaded successfully.")
        except Exception as e:
            print(f"❌ Failed to load SentenceTransformer model: {e}")
            raise
    return _embedding_model
# ----------------------------------------

# Initialize Pinecone Client
try:
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    index = pc.Index(settings.PINECONE_INDEX_NAME)
    print("✅ Pinecone client initialized successfully.")
except Exception as e:
    print(f"❌ CRITICAL ERROR: Could not initialize Pinecone. Check API key and index name. Error: {e}")
    raise

def split_text(text: str, chunk_size=500, chunk_overlap=100) -> list[str]:
    """Splits a long text into smaller, manageable chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

async def embed_and_upsert(chunks: list[str], namespace: str):
    """Embeds text chunks and upserts them into the Pinecone index in batches."""
    print(f"🚀 Starting embedding and upsert for {len(chunks)} chunks in namespace '{namespace}'.")
    try:
        embedding_model = get_embedding_model() # Lazily load the model
        
        batch_size = 100
        total_inserted = 0

        for i in range(0, len(chunks), batch_size):
            batch_texts = chunks[i:i + batch_size]
            current_batch_num = (i // batch_size) + 1
            print(f"📦 Processing batch {current_batch_num}...")

            # Generate embeddings. This is a CPU-intensive operation.
            embeddings = embedding_model.encode(batch_texts, show_progress_bar=False).tolist()

            vectors = [
                {"id": f"{namespace}_{total_inserted + j}", "values": emb, "metadata": {"text": txt}}
                for j, (emb, txt) in enumerate(zip(embeddings, batch_texts))
            ]

            # Upsert the batch to Pinecone asynchronously
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: index.upsert(vectors=vectors, namespace=namespace)
            )
            total_inserted += len(vectors)
            print(f"✅ Upserted batch {current_batch_num}. Total vectors inserted: {total_inserted}")

        print(f"🎉 Finished upserting all {total_inserted} vectors.")
        return {"status": "success", "inserted": total_inserted}

    except Exception as e:
        print(f"❌ Error during embed_and_upsert: {e}")
        raise  # Re-raise the exception to be handled by the caller

async def retrieve_from_kb(query: str, agent_id: str, top_k: int = 3) -> list[str]:
    """Retrieves relevant text chunks from Pinecone based on a query."""
    try:
        embedding_model = get_embedding_model()
        query_vector = embedding_model.encode(query).tolist()
        
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: index.query(
                vector=query_vector,
                namespace=agent_id,
                top_k=top_k,
                include_metadata=True
            )
        )
        # Return only the text from the metadata of each match
        return [match.metadata.get("text", "") for match in results.matches]

    except Exception as e:
        print(f"❌ Error during retrieve_from_kb: {e}")
        return [] # Return an empty list on failure to prevent crashes

