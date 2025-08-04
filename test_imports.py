#!/usr/bin/env python3
"""
A diagnostic script to test library import times.

This helps identify which packages might be causing slow startup times
or hanging during deployment on platforms like Render.

Usage:
- Run from the terminal: python test_imports.py
"""
import time

IMPORTS_TO_TEST = {
    "Core Libraries": [
        ("FastAPI", "from fastapi import FastAPI"),
        ("Pydantic", "from pydantic import BaseModel"),
        ("Uvicorn", "import uvicorn"),
    ],
    "Service Libraries": [
        ("AIOHTTP", "import aiohttp"),
        ("PDFPlumber", "import pdfplumber"),
        ("Pinecone Client", "from pinecone import Pinecone"),
        ("Groq", "from groq import Groq"),
    ],
    "Heavy AI/ML Libraries (Potential for slowness)": [
        ("LangChain", "from langchain.text_splitter import RecursiveCharacterTextSplitter"),
        ("PyTorch", "import torch"),
        ("SentenceTransformers", "from sentence_transformers import SentenceTransformer"),
    ]
}

def test_import(name: str, statement: str):
    """Tests a single import statement and prints the time taken."""
    print(f"  - Testing '{name}'...", end='', flush=True)
    start_time = time.time()
    try:
        exec(statement, globals())
        elapsed = (time.time() - start_time) * 1000
        print(f" ✅ OK ({elapsed:.2f} ms)")
    except Exception as e:
        elapsed = (time.time() - start_time) * 1000
        print(f" ❌ FAILED ({elapsed:.2f} ms)\n    Error: {e}")

def main():
    """Runs the import tests for all configured libraries."""
    print("🚀 Running diagnostic import tests...\n")
    
    for category, imports in IMPORTS_TO_TEST.items():
        print(f"--- {category} ---")
        for name, statement in imports:
            test_import(name, statement)
        print()

    print("✅ Diagnostic tests complete.")
    print("Check for any FAILED imports or those with very high loading times (>1000ms).")

if __name__ == "__main__":
    main()

