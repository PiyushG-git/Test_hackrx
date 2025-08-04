# services/hf_model.py
import os
import asyncio
from groq import Groq
from config.settings import settings

# Initialize the Groq client once.
try:
    client = Groq(api_key=settings.GROQ_API_KEY)
    print("✅ Groq client initialized successfully.")
except Exception as e:
    print(f"❌ CRITICAL ERROR: Could not initialize Groq client. Check GROQ_API_KEY. Error: {e}")
    client = None

async def ask_gpt(context: str, question: str) -> str:
    """
    Generates an answer using the Groq API based on provided context and a question.
    """
    if not client:
        return "Error: Language model service is not available."

    system_prompt = (
        "Answer the user's question based on the provided context. Be concise and factual. "
        "If the context does not contain the answer, state that the information is not available in the document. "
        "Do not use markdown. Respond in a single, clear paragraph under 75 words."
    )
    user_prompt = f"Context:\n---\n{context}\n---\n\nQuestion: {question}"

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model="llama3-8b-8192",  # Using a faster model for better response times
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=150,
            )
        )
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        print(f"❌ Error calling Groq API: {e}")
        return "Sorry, an error occurred while generating the answer."

