# src/rag.py
from typing import List
from .config import USE_OPENAI, OPENAI_MODEL
try:
    from .openai_compat import chat_completion_create
except Exception:
    chat_completion_create = None

def _system_prompt():
    return ("You are a clear teaching assistant. Use ONLY the context passages provided. "
            "Answer in plain language for students. Cite sources as [SOURCE n]. "
            "If the answer is not present, say 'I don't know based on the provided documents.'")

def generate_answer(question: str, contexts: List[str], max_tokens: int = 400) -> str:
    contexts = [c if isinstance(c, str) else str(c) for c in (contexts or [])]
    if not contexts:
        return "No context retrieved. Index a document first."
    ctxs = []
    for i,c in enumerate(contexts):
        s = c.strip().replace("\n"," ")
        if len(s)>1200: s = s[:1200]+"..."
        ctxs.append(f"[SOURCE {i+1}]\n{s}\n")
    ctx_block = "\n".join(ctxs)
    sys = _system_prompt()
    user = f"{sys}\n\nContext:\n{ctx_block}\n\nQuestion: {question}\nAnswer concisely (3-6 sentences). Cite sources like [SOURCE 1]."
    if USE_OPENAI and chat_completion_create:
        try:
            resp = chat_completion_create(model=OPENAI_MODEL, messages=[{"role":"system","content":sys},{"role":"user","content":user}], max_tokens=max_tokens, temperature=0.0)
            try: return resp["choices"][0]["message"]["content"].strip()
            except Exception: return resp["choices"][0].get("text","").strip()
        except Exception as e:
            return f"(OpenAI failed: {e})\n\nBased on retrieved passages:\n\n{ctx_block[:1500]}"
    # fallback
    return "(Local fallback) Based on retrieved passages:\n\n" + ctx_block[:1200]
