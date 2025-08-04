#!/usr/bin/env python3
"""
Standalone script to embed a local text file (e.g., extracted_text.txt)
into a specified Pinecone namespace.

Usage:
1. Make sure 'extracted_text.txt' is in the same directory.
2. Run from the terminal: python embed_text_file.py
"""
import os
import asyncio
from config.settings import settings
from services.vector_store import split_text, embed_and_upsert

# --- Configuration ---
# The local file to read text from.
SOURCE_TEXT_FILE = "extracted_text.txt"
# The Pinecone namespace to upsert the vectors into.
TARGET_NAMESPACE = "manual_embedding_v1"
# ---------------------

async def main():
    """Main function to run the embedding process."""
    print("🚀 Starting manual text file embedding process...")
    
    # Validate settings first
    try:
        settings.validate()
    except ValueError as e:
        print(f"❌ Configuration Error: {e}")
        return

    # 1. Check if the source text file exists
    if not os.path.exists(SOURCE_TEXT_FILE):
        print(f"❌ Error: Source file not found at '{SOURCE_TEXT_FILE}'.")
        print("Please create this file and add the text you want to embed.")
        return

    # 2. Load and process the text
    try:
        with open(SOURCE_TEXT_FILE, 'r', encoding='utf-8') as f:
            text = f.read()
        
        if not text or not text.strip():
            print("❌ Error: The source file is empty or contains only whitespace.")
            return
            
        print(f"📄 Loaded {len(text)} characters from '{SOURCE_TEXT_FILE}'.")

        # 3. Split text into chunks
        chunks = split_text(text)
        usable_chunks = [c for c in chunks if len(c.strip()) > 25]
        
        if not usable_chunks:
            print("❌ Error: No usable text chunks (>25 chars) could be created from the file.")
            return
            
        print(f"🧾 Split text into {len(usable_chunks)} usable chunks.")

        # 4. Embed and upsert the chunks
        # This will use the same logic and lazy-loading model as the main API
        print(f"⏳ Now embedding chunks into Pinecone namespace: '{TARGET_NAMESPACE}'...")
        await embed_and_upsert(usable_chunks, TARGET_NAMESPACE)
        
        print("\n🎉 Successfully processed and embedded the text file!")

    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")

if __name__ == "__main__":
    # This allows the script to run its async main function
    asyncio.run(main())

