# src/config.py
import os

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
SUMMARIZER_MODEL = os.getenv("SUMMARIZER_MODEL", "sshleifer/distilbart-cnn-12-6")
FLAN_MODEL = os.getenv("FLAN_MODEL", "google/flan-t5-small")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))

PERSIST_DIR_BASE = os.getenv("PERSIST_DIR_BASE", "faiss_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1200))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
SUMMARIZER_DEVICE = int(os.getenv("SUMMARIZER_DEVICE", "-1"))  # -1 CPU, >=0 GPU
