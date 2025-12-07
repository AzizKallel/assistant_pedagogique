# src/summarizer.py
"""
Fast, local summarizer optimized for CPU and very large documents.
Model: sshleifer/distilbart-cnn-12-6 (DistilBART)
Behavior:
 - token-aware chunking (fewer chunks than previous)
 - faster generation params
 - quick test helper to summarize only the head of a document
Environment:
 - SUMMARIZER_MODEL (optional) default uses distilbart
 - SUMMARIZER_DEVICE (optional) -1 for CPU
"""

import os
from typing import List

MODEL_NAME = os.getenv("SUMMARIZER_MODEL", "sshleifer/distilbart-cnn-12-6")
DEVICE = int(os.getenv("SUMMARIZER_DEVICE", "-1"))  # -1 CPU, 0 GPU

_tokenizer = None
_pipeline = None
_model_max = None

def _ensure_model():
    global _tokenizer, _pipeline, _model_max
    if _pipeline is not None and _tokenizer is not None:
        return
    try:
        from transformers import AutoTokenizer, pipeline, AutoConfig
    except Exception as e:
        raise RuntimeError("Install transformers and torch: pip install transformers torch sentencepiece") from e

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    try:
        cfg = AutoConfig.from_pretrained(MODEL_NAME)
        _model_max = getattr(cfg, "max_position_embeddings", 1024)
    except Exception:
        _model_max = 1024

    # Use device variable (CPU by default)
    _pipeline = pipeline("summarization", model=MODEL_NAME, tokenizer=_tokenizer, device=DEVICE)

def _chunk_by_tokens(text: str, max_tokens: int, overlap_tokens: int = 40) -> List[str]:
    _ensure_model()
    if not text:
        return []
    tokens = _tokenizer.encode(text, add_special_tokens=False)
    n = len(tokens)
    if n <= max_tokens:
        return [text]
    chunks = []
    start = 0
    while start < n:
        end = min(start + max_tokens, n)
        chunk_tokens = tokens[start:end]
        chunk_text = _tokenizer.decode(chunk_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        chunks.append(chunk_text)
        # move forward with a modest overlap
        start = max(end - overlap_tokens, end)
    return chunks

def _summarize_piece(piece: str, summary_kind: str):
    _ensure_model()
    # Fast generation params for DistilBART
    if summary_kind == "short":
        max_len, min_len = 100, 20
    elif summary_kind == "medium":
        max_len, min_len = 180, 40
    else:
        max_len, min_len = 320, 80

    # keep generation fast: do_sample=False and lower max_len
    try:
        out = _pipeline(piece, max_length=max_len, min_length=min_len, do_sample=False)
        return out[0]["summary_text"].strip()
    except Exception:
        # fallback quick truncation
        return piece[: max(200, min_len*4)] + ("..." if len(piece) > max(200, min_len*4) else "")

def summarize_text(text: str, length: str = "short") -> str:
    """
    Fast summarization entrypoint.
    - length: 'short' | 'medium' | 'long' (short is recommended for very large docs)
    """
    if not text or not text.strip():
        return ""

    # Load model/tokenizer
    _ensure_model()

    # Reserve tokens for generation; set a larger chunk size to reduce number of chunks.
    # For DistilBART we use ~800 token input per chunk (safe & faster).
    reserve_for_generation = 200
    max_input = (_model_max or 1024) - reserve_for_generation
    max_input = min(900, max(512, max_input))  # clamp between 512 and 900

    # make chunks (token-aware)
    chunks = _chunk_by_tokens(text, max_tokens=max_input, overlap_tokens=60)

    # If doc is huge, optionally reduce number of chunks by sampling (to speed up)
    # We'll keep the first 40 chunks and sample the rest to cap runtime.
    max_chunks_allowed = 40  # safe cap for CPU
    if len(chunks) > max_chunks_allowed:
        # keep first few and evenly sample the remainder
        head = chunks[:20]
        tail = chunks[20:]
        # sample up to (max_chunks_allowed - len(head)) from tail evenly
        need = max_chunks_allowed - len(head)
        if need > 0 and len(tail) > 0:
            step = max(1, len(tail) // need)
            sampled_tail = [tail[i] for i in range(0, len(tail), step)][:need]
        else:
            sampled_tail = []
        chunks = head + sampled_tail

    # Summarize each chunk quickly
    partials = []
    for ch in chunks:
        s = _summarize_piece(ch, summary_kind=length)
        partials.append(" ".join(s.split()))

    # Merge partials and run one final quick pass (short/medium)
    merged = " ".join(partials)
    final_kind = "short" if length == "short" else "medium"
    final = _summarize_piece(merged, final_kind)

    # For short output return bullets
    if length == "short":
        sents = [seg.strip() for seg in final.split(". ") if seg.strip()]
        bullets = sents[:6]
        return "\n".join("- " + b.rstrip(".") + "." for b in bullets)

    return final

# Quick helper to test only the head of the document (fast)
def summarize_head(text: str, chars: int = 10000, length: str = "short") -> str:
    return summarize_text(text[:chars], length=length)
