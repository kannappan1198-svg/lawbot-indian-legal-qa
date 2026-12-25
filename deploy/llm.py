"""Groq chat calls, follow-up rewriting and grounded answering."""
import os
import requests

URL = "https://api.groq.com/openai/v1/chat/completions"
SYSTEM = ("You are LawBot, an assistant for Indian law (Constitution, IPC, CrPC). "
          "Answer only from the numbered records and cite them like [1]. "
          "If they do not answer the question, say so. Never invent sections or cases.")


def chat(messages, max_tokens=900):
    r = requests.post(
        URL, timeout=30,
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={"model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
              "messages": messages, "temperature": 0,
              "reasoning_effort": "low", "max_completion_tokens": max_tokens})
    r.raise_for_status()
    return (r.json()["choices"][0]["message"]["content"] or "").strip()


def standalone_question(question, history):
    """History-aware step: turn a follow-up into a self-contained search query."""
    if not history:
        return question
    past = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
    return chat([{"role": "system", "content": "Rewrite the last question so it stands alone. Return only the question."},
                 {"role": "user", "content": f"{past}\nlast question: {question}"}], 500) or question


def answer(question, records):
    context = "\n".join(f"[{i}] ({r['source']}) Q: {r['instruction']} A: {r['output']}"
                        for i, r in enumerate(records, 1))
    return chat([{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": f"Records:\n{context}\n\nQuestion: {question}"}])
