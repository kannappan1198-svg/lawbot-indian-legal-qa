
# ================================================================
# LAWBOT PHASE 3: COMPLETE RAG + FINE-TUNED QWEN + INTERACTIVE CHAT
# Loads Phase 2 adapter from Google Drive. Does NOT retrain.
# RAG: Sentence Transformers + ChromaDB + retrieved legal QA records
# ================================================================

import os, sys, json, subprocess, re, hashlib, shutil
from pathlib import Path

# -------------------- 1. INSTALL DEPENDENCIES --------------------

def install_if_missing(import_name, package_name):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", package_name
        ])

install_if_missing("chromadb", "chromadb")
install_if_missing("sentence_transformers", "sentence-transformers")
install_if_missing("unsloth", "unsloth")

# -------------------- 2. MOUNT GOOGLE DRIVE ---------------------

try:                                   # Colab only; skipped on a normal machine
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import torch
import chromadb
from sentence_transformers import SentenceTransformer
from unsloth import FastLanguageModel

# -------------------- 3. CONFIGURATION --------------------------

DRIVE_DIR = Path(os.environ.get("LAWBOT_ROOT", "/content/drive/MyDrive/LawBot_21CSE658T"))

ADAPTER_DIR = DRIVE_DIR / "phase2_finetune" / "lawbot_adapter"
CORPUS_FILE = DRIVE_DIR / "phase1_data" / "lawbot_cleaned.jsonl"

# Keep the RAG index in Drive so it can be reused in later sessions.
CHROMA_DIR = DRIVE_DIR / "phase3_rag" / "chroma_db"

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 300
TOP_K = 4

SYSTEM_PROMPT = (
    "You are LawBot, an assistant for Indian law, including the "
    "Constitution and the IPC and CrPC. Answer educational legal "
    "questions using the retrieved reference material. "
    "Use only relevant information from the supplied context. "
    "Cite supporting records using their supplied labels, such as "
    "[Source: IPC | Record: abc123]. "
    "If the context does not support an answer, explicitly say that "
    "the retrieved material is insufficient. Do not invent sections, "
    "articles, quotations, cases or citations. "
    "Distinguish retrieved information from general knowledge. "
    "Mention that applicable laws and amendments should be verified."
)

if not torch.cuda.is_available():
    raise RuntimeError(
        "A CUDA GPU is required for this configuration. "
        "In Colab, select Runtime > Change runtime type > GPU."
    )

if not ADAPTER_DIR.is_dir():
    raise FileNotFoundError(
        f"Saved adapter not found: {ADAPTER_DIR}\n"
        "Check the folder in Google Drive."
    )

if not CORPUS_FILE.is_file():
    raise FileNotFoundError(
        f"Legal corpus not found: {CORPUS_FILE}\n"
        "Check phase1_data/lawbot_cleaned.jsonl in Google Drive."
    )

print("GPU:", torch.cuda.get_device_name(0))
print("Adapter:", ADAPTER_DIR)
print("Corpus:", CORPUS_FILE)

# -------------------- 4. LOAD LEGAL QA CORPUS -------------------

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print("Skipping invalid JSON at line:", line_no)
    return rows

rows = read_jsonl(CORPUS_FILE)

def get_field(row, candidates):
    for key in candidates:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""

documents = []
metadatas = []
ids = []

for row in rows:
    question = get_field(
        row, ["instruction", "question", "input", "prompt", "query"]
    )
    answer = get_field(
        row, ["output", "answer", "response", "completion"]
    )
    source = get_field(row, ["source", "law", "document"]) or "Unknown"
    split = get_field(row, ["split"]) or "unknown"

    if not question or not answer:
        continue

    # Each QA pair is one retrievable legal knowledge record.
    text = (
        f"Legal source: {source}\n"
        f"Question: {question}\n"
        f"Answer: {answer}"
    )

    # Stable ID: re-running does not create duplicate records.
    record_id = hashlib.sha256(
        f"{source}|{question}|{answer}".encode("utf-8")
    ).hexdigest()[:24]

    documents.append(text)
    ids.append(record_id)
    metadatas.append({
        "source": source,
        "question": question[:1000],
        "split": split
    })

if not documents:
    raise ValueError(
        "No valid question-answer records found. "
        "Inspect the keys in lawbot_cleaned.jsonl."
    )

print("Valid RAG records:", len(documents))
print("Sources:", sorted(set(m["source"] for m in metadatas)))

# -------------------- 5. BUILD / LOAD CHROMADB INDEX ------------

print("\nLoading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
COLLECTION_NAME = "lawbot_legal_qa_v1"

# Rebuild only if the corpus fingerprint changes.
fingerprint = hashlib.sha256(
    "\n".join(ids).encode("utf-8")
).hexdigest()

try:
    client.delete_collection(COLLECTION_NAME)
except Exception:
    pass

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={
        "hnsw:space": "cosine",
        "corpus_fingerprint": fingerprint
    }
)

# Batch embedding avoids encoding the entire corpus at once.
BATCH_SIZE = 64

for start in range(0, len(documents), BATCH_SIZE):
    end = min(start + BATCH_SIZE, len(documents))

    batch_docs = documents[start:end]
    batch_ids = ids[start:end]
    batch_meta = metadatas[start:end]

    embeddings = embedder.encode(
        batch_docs,
        normalize_embeddings=True,
        show_progress_bar=False
    ).tolist()

    collection.add(
        ids=batch_ids,
        documents=batch_docs,
        metadatas=batch_meta,
        embeddings=embeddings
    )

print("ChromaDB index built:", collection.count(), "records")
print("Index location:", CHROMA_DIR)

# -------------------- 6. LOAD SAVED FINE-TUNED MODEL ------------

print("\nLoading the saved QLoRA adapter...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(ADAPTER_DIR),
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    dtype=None
)

FastLanguageModel.for_inference(model)

print("Fine-tuned LawBot loaded. No training performed.")

# -------------------- 7. RETRIEVAL FUNCTION ---------------------

def retrieve_context(question, top_k=TOP_K):
    query_embedding = embedder.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for doc, meta, distance, record_id in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        result["ids"][0]
    ):
        retrieved.append({
            "text": doc,
            "source": meta.get("source", "Unknown"),
            "question": meta.get("question", ""),
            "record_id": record_id,
            "distance": float(distance)
        })

    return retrieved

# -------------------- 8. RAG ANSWERING FUNCTION ----------------

def ask_lawbot(question, top_k=TOP_K, show_retrieval=True):
    question = question.strip()

    if not question:
        return "Please enter a legal question."

    # A. Retrieve relevant records from ChromaDB.
    retrieved = retrieve_context(question, top_k=top_k)

    # B. Format retrieved records and their traceable labels.
    context_blocks = []

    for item in retrieved:
        label = (
            f"[Source: {item['source']} | "
            f"Record: {item['record_id']}]"
        )
        context_blocks.append(
            f"{label}\n{item['text']}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    # C. Give the question AND retrieved context to the model.
    user_prompt = (
        "Retrieved legal reference material:\n\n"
        f"{context}\n\n"
        "User question:\n"
        f"{question}\n\n"
        "Answer the user's question using the retrieved context. "
        "Cite the relevant record labels exactly as provided. "
        "If the records do not contain enough information, say so."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    # D. Use the original Qwen chat template.
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH - MAX_NEW_TOKENS
    ).to("cuda")

    # E. Generate with the fine-tuned model.
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    answer_tokens = output_ids[
        :, inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.batch_decode(
        answer_tokens,
        skip_special_tokens=True
    )[0].strip()

    if show_retrieval:
        print("\n" + "=" * 65)
        print("RETRIEVED CONTEXT")
        print("=" * 65)

        for i, item in enumerate(retrieved, start=1):
            print(
                f"{i}. Source={item['source']} | "
                f"Distance={item['distance']:.4f}"
            )
            print("   Related question:", item["question"])
            print("   Record ID:", item["record_id"])

        print("\n" + "=" * 65)
        print("LAWBOT ANSWER")
        print("=" * 65)
        print(answer)
        print("=" * 65)

    return answer

# -------------------- 9. TEST THE COMPLETE RAG PIPELINE --------

test_question = (
    "What is the purpose of Article 21 of the Constitution of India?"
)

print("\nTEST QUESTION:", test_question)
test_answer = ask_lawbot(test_question)

# -------------------- 10. INTERACTIVE LEGAL CHAT ----------------

print("\nLawBot is ready!")
print("Ask a question or type 'exit' to stop.")

while True:
    try:
        question = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nChat ended.")
        break

    if question.lower() in {"exit", "quit", "stop"}:
        print("LawBot session ended.")
        break

    if not question:
        continue


    try:
        ask_lawbot(question)
    except Exception as e:
        print("Error processing question:", type(e).__name__, str(e)[:500])
