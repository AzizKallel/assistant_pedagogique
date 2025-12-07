# src/openai_compat.py
import os
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))

if USE_OPENAI:
    try:
        # new OpenAI interface
        from openai import OpenAI
        client = OpenAI()
        def chat_completion_create(model: str, messages: list, max_tokens: int = 300, temperature: float = 0.0):
            return client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
    except Exception:
        # fallback to legacy
        import openai
        def chat_completion_create(model: str, messages: list, max_tokens: int = 300, temperature: float = 0.0):
            return openai.ChatCompletion.create(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
else:
    def chat_completion_create(model: str, messages: list, max_tokens: int = 300, temperature: float = 0.0):
        raise RuntimeError("OPENAI_API_KEY not set")
