# services/rag_service.py
import asyncio
import re
from pinecone import Pinecone
from config.settings import settings
from services.vector_store import embed_and_upsert, retrieve_from_kb, split_text
from services.pdf_parser import download_pdf_to_temp, extract_text_from_pdf
from services.hf_model import ask_gpt

# Initialize Pinecone
try:
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    index = pc.Index(settings.PINECONE_INDEX_NAME)
except Exception as e:
    print(f"❌ CRITICAL ERROR initializing Pinecone in RAG service: {e}")
    raise

def generate_namespace_from_url(url: str) -> str:
    """Cleans a URL to create a valid Pinecone namespace."""
    url = re.sub(r'^https?:\/\/', '', url)
    namespace = re.sub(r'[^a-zA-Z0-9-]', '_', url)
    return namespace[:511].lower() # Max namespace length is 512

async def process_documents_and_questions(pdf_url: str, questions: list[str]) -> dict:
    """The main orchestration function for the RAG pipeline."""
    agent_id = generate_namespace_from_url(pdf_url)
    print(f"ℹ️  Request received. Generated Namespace/Agent ID: {agent_id}")

    try:
        # Step 1: Check if the document is already processed and embedded
        stats = await asyncio.get_event_loop().run_in_executor(None, lambda: index.describe_index_stats())
        namespace_exists = agent_id in (stats.get('namespaces', {}) or {})

        # Step 2: If not, process the PDF. This is the slow part.
        if not namespace_exists:
            print(f"🆕 Namespace '{agent_id}' not found. Starting one-time PDF processing...")
            # This entire block is the long-running task for new documents
            local_pdf_path = await download_pdf_to_temp(pdf_url)
            raw_text = extract_text_from_pdf(local_pdf_path)
            
            if not raw_text or not raw_text.strip():
                raise Exception("No text could be extracted from the PDF.")
            
            chunks = split_text(raw_text)
            usable_chunks = [c for c in chunks if len(c.strip()) > 25]
            
            if not usable_chunks:
                raise Exception("No usable text chunks (>25 chars) found in PDF.")
            
            print(f"⏳ Embedding {len(usable_chunks)} chunks. This may take a few moments...")
            await embed_and_upsert(usable_chunks, agent_id)
            print(f"✅ Finished embedding for namespace '{agent_id}'.")
        else:
            print(f"✅ Namespace '{agent_id}' already exists. Skipping PDF processing and embedding.")

        # Step 3: Concurrently process all questions for the document
        async def process_single_question(question: str):
            try:
                print(f"🧠 Processing question: '{question[:50]}...'")
                # Retrieve relevant context from Pinecone
                context_chunks = await retrieve_from_kb(question, agent_id)
                
                if not context_chunks:
                    context = "No specific context available in the document."
                else:
                    context = "\n\n".join(context_chunks)

                # Generate a precise answer using the context
                answer = await ask_gpt(context, question)
                return question, answer
            except Exception as e:
                print(f"❌ Failed to process question '{question[:50]}...': {e}")
                return question, "An internal error prevented this question from being answered."

        tasks = [process_single_question(q) for q in questions]
        results_list = await asyncio.gather(*tasks)
        
        return dict(results_list)

    except Exception as e:
        print(f"❌ A critical error occurred in the RAG pipeline: {e}")
        # Re-raise to be caught by the API endpoint's error handler
        raise

