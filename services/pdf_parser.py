# services/pdf_parser.py
import pdfplumber
import aiohttp
import asyncio
import tempfile
import os

async def download_pdf_to_temp(url: str) -> str:
    """
    Downloads a PDF from a URL to a temporary local file and returns the file path.
    """
    print(f"⬇️ Downloading PDF from: {url}")
    timeout = aiohttp.ClientTimeout(total=60) # 60-second timeout for downloads
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url) as response:
                response.raise_for_status() # Raises an exception for bad status codes (4xx or 5xx)
                content = await response.read()
                
                # Create a temporary file to store the PDF content
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(content)
                    print(f"✅ PDF downloaded to temporary file: {tmp.name}")
                    return tmp.name
    except asyncio.TimeoutError:
        raise Exception("PDF download timed out after 60 seconds.")
    except Exception as e:
        raise Exception(f"Failed to download PDF: {str(e)}")

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts all text from a local PDF file using pdfplumber.
    """
    print(f"📄 Extracting text from: {pdf_path}")
    full_text = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if not pdf.pages:
                raise ValueError("PDF has no pages.")
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    full_text.append(text)
            
        extracted = "\n".join(full_text)
        print(f"✅ Extracted {len(extracted)} characters from the PDF.")
        return extracted
    except Exception as e:
        print(f"❌ Could not extract text from PDF: {e}")
        raise
    finally:
        # Clean up the temporary file after text extraction
        if os.path.exists(pdf_path):
            os.unlink(pdf_path)
            print(f"🗑️ Deleted temporary file: {pdf_path}")

