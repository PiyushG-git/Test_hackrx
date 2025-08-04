#!/usr/bin/env python3
"""
Standalone script to test retrieving embeddings from a Pinecone namespace.

Usage:
- Run from the terminal: python test_embeddings.py
- The script will enter an interactive mode.
"""
import os
import asyncio
from config.settings import settings
from services.vector_store import retrieve_from_kb
from pinecone import Pinecone

async def interactive_test():
    """Runs an interactive session to test queries against Pinecone."""
    
    print("\n--- Pinecone Interactive Search Test ---")
    namespace = input("Enter the Pinecone namespace to test (e.g., manual_embedding_v1): ").strip()
    if not namespace:
        print("❌ Namespace cannot be empty. Exiting.")
        return

    print(f"\n🎯 Testing against namespace: '{namespace}'. Type 'exit' or 'quit' to stop.")
    
    while True:
        query = input("\nEnter your test query: ").strip()
        if query.lower() in ['exit', 'quit']:
            break
        if not query:
            continue

        print(f"\n🔍 Searching for: '{query}'...")
        
        try:
            # Use the same retrieval function as the main API
            retrieved_chunks = await retrieve_from_kb(query, namespace, top_k=3)
            
            if not retrieved_chunks:
                print("\n⚠️ No results found.")
            else:
                print(f"\n✅ Found {len(retrieved_chunks)} results:")
                for i, chunk in enumerate(retrieved_chunks, 1):
                    print(f"\n--- Result {i} ---")
                    print(chunk)
                    print("--------------------")

        except Exception as e:
            print(f"\n❌ An error occurred during search: {e}")

async def main():
    """Main function to initialize and run the test."""
    print("🚀 Starting embedding test script...")

    try:
        settings.validate()
        # Also check Pinecone connection
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        print(f"✅ Connected to Pinecone. Index: '{settings.PINECONE_INDEX_NAME}'")
        print("Indices found:", pc.list_indexes().names())
    except Exception as e:
        print(f"❌ Configuration or Connection Error: {e}")
        return

    await interactive_test()
    print("\n👋 Exiting test script.")

if __name__ == "__main__":
    asyncio.run(main())

