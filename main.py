# main.py
from fastapi import FastAPI
from api.routes import router as hackrx_router
from config.settings import settings

# Validate settings on startup
try:
    settings.validate()
    print("✅ Environment variables validated successfully.")
except ValueError as e:
    print(f"❌ Configuration Error: {e}")
    # Exit if essential settings are missing
    exit(1)


app = FastAPI(
    title="HackRx RAG API",
    description="An API for processing documents and answering questions using RAG.",
    version="1.0.0"
)

# Include the main router
app.include_router(hackrx_router, prefix="/api/v1")

@app.get("/", tags=["Health Check"])
def health_check():
    """
    A simple health check endpoint to confirm the API is running.
    """
    return {"status": "ok", "message": "API is running"}

