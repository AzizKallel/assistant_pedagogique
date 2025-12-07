# src/utils_io.py
import os
from typing import Optional
import pdfplumber
from pypdf import PdfReader

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "uploaded_docs")
os.makedirs(BASE_DIR, exist_ok=True)

def save_uploaded_file(uploaded_file, dest_filename: Optional[str] = None) -> str:
    dest_filename = dest_filename or uploaded_file.name
    dest_path = os.path.join(BASE_DIR, dest_filename)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path

def extract_text_from_pdf(path: str) -> str:
    pages = []
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    pages.append(t)
    except Exception:
        try:
            reader = PdfReader(path)
            for p in reader.pages:
                t = p.extract_text()
                if t:
                    pages.append(t)
        except Exception:
            return ""
    return "\n\n".join(pages)
