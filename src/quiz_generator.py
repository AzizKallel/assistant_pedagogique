# src/quiz_generator.py
import json
import random
import re
from .config import FLAN_MODEL, USE_OPENAI, OPENAI_MODEL

try:
    from .openai_compat import chat_completion_create
except Exception:
    chat_completion_create = None


# --------------------- Helpers ------------------------

def _split_sentences(text):
    s = re.split(r'(?<=[.!?])\s+', text.strip())
    return [seg.strip() for seg in s if len(seg.strip()) > 40]


def _collect_words(text):
    words = re.findall(r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{4,}\b", text)
    seen = set()
    out = []
    for w in words:
        lw = w.lower()
        if lw not in seen:
            seen.add(lw)
            out.append(w)
    return out


def _choose_word(sentence, pool):
    words = re.findall(r"\b[A-Za-zÀ-ÖØ-öø-ÿ]{4,}\b", sentence)
    if not words:
        return random.choice(pool) if pool else "term"
    words_sorted = sorted(words, key=lambda x: len(x), reverse=True)
    for w in words_sorted:
        if w.lower() in (p.lower() for p in pool):
            return w
    return words_sorted[0]


def _distractors(correct, pool, k=3):
    cand = [p for p in pool if p.lower() != correct.lower()]
    random.shuffle(cand)
    chosen = []
    for c in cand:
        if len(chosen) >= k:
            break
        if c not in chosen:
            chosen.append(c)
    while len(chosen) < k:
        s = list(correct)
        random.shuffle(s)
        fake = "".join(s).capitalize()
        if fake.lower() != correct.lower():
            chosen.append(fake)
    return chosen


def _format(question_text, correct, distractors):
    choices = [correct] + distractors
    random.shuffle(choices)
    letters = ['A', 'B', 'C', 'D']
    cmap = {letters[i]: choices[i] for i in range(4)}

    correct_letter = next(k for k, v in cmap.items() if v.lower() == correct.lower())

    return {
        "question": question_text,
        "choices": [cmap[l] for l in letters],
        "answer": correct_letter,
        "explanation": f"The correct answer is '{correct}'."
    }


# --------------------- Fallback Rule-Based Quiz ------------------------

def _rule_quiz(text, num):
    sents = _split_sentences(text)
    pool = _collect_words(text)

    if not sents:
        chunks = [text[i:i + 200] for i in range(0, len(text), 200)]
        sents = chunks

    step = max(1, len(sents) // num)
    idxs = [min(i * step, len(sents) - 1) for i in range(num)]
    selected = [sents[i] for i in idxs]

    out = []
    for sent in selected:
        target = _choose_word(sent, pool)
        distractors = _distractors(target, pool, 3)

        q = re.sub(re.escape(target), "_____", sent, flags=re.IGNORECASE)
        if "_____" not in q:
            q = sent + " (Which term fits best?)"

        out.append(_format(q, target, distractors))

    return json.dumps(out, ensure_ascii=False, indent=2)


# --------------------- LLM Attempt (if OpenAI available) ------------------------

def _llm_quiz(text, num):
    prompt = (
        f"Create EXACTLY {num} multiple-choice questions (A-D) from the text below. "
        "Output as a JSON array: "
        "[{\"question\":..., \"choices\":[...], \"answer\":\"A-D\", \"explanation\":...}, ...].\n\n"
        "Text:\n" + text[:3000]
    )

    messages = [{"role": "user", "content": prompt}]
    resp = chat_completion_create(
        model=OPENAI_MODEL,
        messages=messages,
        max_tokens=800,
        temperature=0.2
    )

    try:
        out = resp["choices"][0]["message"]["content"].strip()
    except Exception:
        out = resp["choices"][0].get("text", "").strip()

    # try to parse JSON
    try:
        parsed = json.loads(out)
        if isinstance(parsed, list) and len(parsed) >= num:
            return json.dumps(parsed[:num], ensure_ascii=False, indent=2)
    except Exception:
        # fallback heuristic
        if out.count('"question"') >= num:
            return out

    return None


# --------------------- Main Function ------------------------

def generate_quiz(text, num_questions=5):
    if not text or text.strip() == "":
        return json.dumps([], ensure_ascii=False)

    # Try OpenAI (if available)
    if USE_OPENAI and chat_completion_create:
        try:
            result = _llm_quiz(text, num_questions)
            if result:
                return result
        except Exception:
            pass

    # Deterministic rule-based fallback
    return _rule_quiz(text, num_questions)
