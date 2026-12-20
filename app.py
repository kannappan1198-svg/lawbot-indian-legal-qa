"""
LawBot Streamlit application
----------------------------
UI for the existing LawBot pipeline:
  * Phase 3: retrieval-augmented legal QA over the cleaned Constitution/CrPC/IPC corpus
  * Phase 5: legal glossary, case-law search and limitation/deadline tools
  * Phase 2 / Phase 4: loads the saved PEFT adapter (GRPO adapter preferred, Phase 2 fallback)

This file does NOT train models. Put the saved model adapters and cleaned corpus under
LAWBOT_ROOT (see README/report), install requirements, then run:
    streamlit run app.py

Environment:
    LAWBOT_ROOT=/path/to/LawBot_21CSE658T
    LAWBOT_CORPUS=/path/to/lawbot_cleaned.jsonl  (optional override)
    INDIANKANOON_TOKEN=...                       (optional)
    COURTLISTENER_TOKEN=...                      (optional)
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

# Shared project tools are in lawbot_tools.py beside this app.py.
from lawbot_tools import rule_route, run_tool

st.set_page_config(page_title="LawBot | Indian Legal Assistant", page_icon="⚖️", layout="wide")

DISCLAIMER = (
    "Educational information only; not legal advice. Laws, amendments, limitation rules, "
    "court holidays and procedural requirements can change. Verify with official sources "
    "and consult a qualified advocate for your specific matter."
)

DEFAULT_ROOT = Path(os.environ.get(
    "LAWBOT_ROOT",
    str(Path.home() / "LawBot_21CSE658T")
))
CORPUS_PATH = Path(os.environ.get(
    "LAWBOT_CORPUS",
    str(DEFAULT_ROOT / "phase1_data" / "lawbot_cleaned.jsonl")
))
PHASE2_ADAPTER = DEFAULT_ROOT / "phase2_finetune" / "lawbot_adapter"
GRPO_ADAPTER = DEFAULT_ROOT / "phase4_rlhf" / "grpo_adapter"
ADAPTER_PATH = GRPO_ADAPTER if (GRPO_ADAPTER / "adapter_config.json").exists() else PHASE2_ADAPTER
CHROMA_PATH = DEFAULT_ROOT / "phase3_rag" / "chroma_db"
COLLECTION_NAME = "lawbot_legal_qa_v1"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4
MAX_NEW_TOKENS = 300

SYSTEM_PROMPT = (
    "You are LawBot, an assistant for Indian law, including the Constitution, IPC and CrPC. "
    "Give concise educational information. For corpus questions, use only relevant retrieved "
    "records, cite their [Source: ... | Record: ...] labels, and say when the retrieved material "
    "is insufficient. Do not invent statutes, citations, cases or dates. "
    "For tool-assisted answers, rely only on the tool result. Explain uncertainty."
)

ROUTER_SYSTEM = (
    "You are LawBot's tool router. Call a tool only for a request to search case law, define "
    "a legal term, or calculate a limitation/deadline. Otherwise do not call a tool."
)

@st.cache_resource(show_spinner="Loading LawBot model and retrieval components…")
def load_components(root_str: str, corpus_str: str, adapter_str: str):
    """Load model, tokenizer, embedding model and persistent Chroma collection once."""
    import torch
    import chromadb
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    corpus_path = Path(corpus_str)
    adapter_path = Path(adapter_str)
    if not corpus_path.is_file():
        raise FileNotFoundError(
            f"Cleaned corpus not found: {corpus_path}. Set LAWBOT_CORPUS or place "
            "lawbot_cleaned.jsonl in phase1_data."
        )
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"No adapter_config.json at {adapter_path}. Restore the Phase 2 adapter "
            "or Phase 4 GRPO adapter from your saved project/Drive."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"torch_dtype": dtype, "trust_remote_code": True}
    if device == "cuda":
        model_kwargs["device_map"] = "auto"
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **model_kwargs)
    model = PeftModel.from_pretrained(base, str(adapter_path))
    if device == "cpu":
        model.to(device)
    model.eval()

    embedder = SentenceTransformer(EMBEDDING_MODEL, device=device)
    client = chromadb.PersistentClient(path=str(Path(root_str) / "phase3_rag" / "chroma_db"))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = client.create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

    # If the persisted collection is empty, seed it from Phase 1's cleaned JSONL.
    if collection.count() == 0:
        rows = []
        with corpus_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        docs, metas, ids = [], [], []
        for row in rows:
            q = str(row.get("instruction") or row.get("question") or row.get("input") or "").strip()
            a = str(row.get("output") or row.get("answer") or row.get("response") or "").strip()
            source = str(row.get("source") or "Unknown").strip()
            split = str(row.get("split") or "unknown")
            if not q or not a:
                continue
            doc = f"Legal source: {source}\nQuestion: {q}\nAnswer: {a}"
            rid = hashlib.sha256(f"{source}|{q}|{a}".encode("utf-8")).hexdigest()[:24]
            docs.append(doc)
            ids.append(rid)
            metas.append({"source": source, "question": q[:1000], "split": split})
        batch_size = 64
        for start in range(0, len(docs), batch_size):
            end = min(start + batch_size, len(docs))
            embeddings = embedder.encode(
                docs[start:end], normalize_embeddings=True, show_progress_bar=False
            ).tolist()
            collection.add(
                ids=ids[start:end], documents=docs[start:end],
                metadatas=metas[start:end], embeddings=embeddings
            )

    return model, tokenizer, embedder, collection, device


def retrieve(question: str, embedder, collection, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    if collection.count() == 0:
        return []
    qemb = embedder.encode([question], normalize_embeddings=True)[0].tolist()
    res = collection.query(
        query_embeddings=[qemb], n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    found = []
    for doc, meta, dist, rid in zip(
        res["documents"][0], res["metadatas"][0],
        res["distances"][0], res["ids"][0]
    ):
        found.append({
            "text": doc, "source": meta.get("source", "Unknown"),
            "question": meta.get("question", ""), "record_id": rid,
            "distance": float(dist)
        })
    return found


def generate(model, tokenizer, device: str, messages: List[Dict[str, str]]) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=3500
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    import torch
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    answer_ids = out[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(answer_ids, skip_special_tokens=True)[0].strip()


def answer_question(question: str, components, top_k: int = TOP_K):
    model, tokenizer, embedder, collection, device = components
    routed = rule_route(question)
    tool_result = None
    tool_name = None
    retrieved = []

    if routed:
        tool_name, args = routed
        tool_result = run_tool(tool_name, args)
        user_content = (
            f"Question: {question}\n\nTool name: {tool_name}\n"
            f"Exact tool result (JSON): {json.dumps(tool_result, ensure_ascii=False)}\n"
            "Answer the user using only the tool result. If it is empty, unavailable or contains "
            "an error, explain that plainly. Do not make up case results or legal dates."
        )
    else:
        retrieved = retrieve(question, embedder, collection, top_k=top_k)
        blocks = []
        for item in retrieved:
            label = f"[Source: {item['source']} | Record: {item['record_id']}]"
            blocks.append(label + "\n" + item["text"])
        context = "\n\n---\n\n".join(blocks) if blocks else "(No corpus records retrieved.)"
        user_content = (
            "Retrieved legal reference material:\n\n" + context +
            "\n\nUser question:\n" + question +
            "\n\nAnswer using the retrieved context only. Cite supporting record labels exactly. "
            "If context is insufficient, say so; do not fabricate citations."
        )

    answer = generate(
        model, tokenizer, device,
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": user_content}]
    )
    return answer, tool_name, tool_result, retrieved


def main():
    st.title("⚖️ LawBot")
    st.caption("Indian legal information assistant | Constitution, IPC, CrPC, legal glossary, case search and deadlines")
    with st.sidebar:
        st.subheader("Project configuration")
        st.write("Model base:", BASE_MODEL)
        st.write("Adapter:", str(ADAPTER_PATH))
        st.write("Corpus:", str(CORPUS_PATH))
        st.write("Retrieval top-k:", TOP_K)
        st.info("The app loads saved artifacts; it does not train or fine-tune.")
        st.caption(DISCLAIMER)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    prompt = st.chat_input("Ask a legal question…")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            components = load_components(str(DEFAULT_ROOT), str(CORPUS_PATH), str(ADAPTER_PATH))
            with st.chat_message("assistant"):
                with st.spinner("Retrieving legal material / checking tool route…"):
                    answer, tool_name, tool_result, retrieved = answer_question(prompt, components)
                st.markdown(answer or "I could not generate an answer.")
                if tool_name:
                    with st.expander(f"Tool details: {tool_name}"):
                        st.json(tool_result)
                if retrieved:
                    with st.expander("Retrieved source records"):
                        for i, rec in enumerate(retrieved, 1):
                            st.markdown(
                                f"**{i}. {rec['source']}** · distance `{rec['distance']:.4f}`  \n"
                                f"Related question: {rec['question']}  \n"
                                f"Record ID: `{rec['record_id']}`"
                            )
                st.caption(DISCLAIMER)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
        except Exception as exc:
            st.error(f"LawBot could not initialize or answer: {type(exc).__name__}: {exc}")
            st.info(
                "Check the saved adapter and corpus paths, install requirements, and use a "
                "machine with enough RAM/VRAM. For first-time indexing, allow the app time to "
                "embed the corpus."
            )

    if st.session_state.chat_history:
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()


if __name__ == "__main__":
    main()
