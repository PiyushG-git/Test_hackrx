# api/routes.py
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, HttpUrl, Field
from typing import List
from services.rag_service import process_documents_and_questions

router = APIRouter()

class HackRxRequest(BaseModel):
    documents: HttpUrl = Field(..., example="https://arxiv.org/pdf/1706.03762.pdf")
    questions: List[str] = Field(..., example=["What is the main idea of the document?", "What are transformers?"])

class HackRxResponse(BaseModel):
    answers: dict

@router.post("/hackrx/run", response_model=HackRxResponse, tags=["RAG"])
async def run_rag_endpoint(payload: HackRxRequest):
    """
    Processes a document from a URL and answers a list of questions about it.
    
    - If the document has not been seen before, it will be downloaded, processed,
      and embedded. This initial request may be slow.
    - Subsequent requests for the same document URL will be much faster as they
      will reuse the existing embeddings.
    """
    try:
        print(f"Received request for URL: {payload.documents}")
        results = await process_documents_and_questions(
            pdf_url=str(payload.documents),
            questions=payload.questions
        )
        return HackRxResponse(answers=results)
    except Exception as e:
        # Catch exceptions from the service layer and return a 500 error
        print(f"❌ An unhandled exception occurred in the endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")

