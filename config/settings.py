# config/settings.py
import os
from dotenv import load_dotenv

# Load .env file if it exists (for local development)
load_dotenv()

class Settings:
    """
    Manages application settings loaded from environment variables.
    """
    # LLM and Vector DB Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    
    # Pinecone Configuration
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

    def validate(self):
        """
        Validates that all required environment variables are set.
        Raises a ValueError if any are missing.
        """
        required_vars = [
            "GROQ_API_KEY",
            "PINECONE_API_KEY",
            "PINECONE_INDEX_NAME"
        ]
        
        missing = [var for var in required_vars if not getattr(self, var)]
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}. Please set them in your deployment environment.")

# Create a single, importable instance of the settings
settings = Settings()

