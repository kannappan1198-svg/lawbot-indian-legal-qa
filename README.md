# ⚖️ LawBot: Indian Legal Q&A Assistant

An intelligent legal assistant for Indian law, built with **LoRA fine-tuning, history-aware RAG with citations, GRPO reinforcement learning, and tool calling**, served through a Gradio/Streamlit app.


> ⚠️ Educational project. Not legal advice.

---

## Problem

General-purpose LLMs hallucinate legal sections and give uncited answers. LawBot grounds answers in the **Constitution, IPC and CrPC**, cites its sources, and calls tools for tasks like limitation dates.

## Architecture

```
User question
     │
     ▼
┌──────────────┐   retrieve    ┌───────────────────────────┐
│ History-aware│ ────────────► │ Vector store              │
│ query rewrite│ ◄──────────── │ (Constitution, IPC, CrPC) │
└──────┬───────┘   top-k docs  └───────────────────────────┘
       ▼
┌──────────────┐  needs tool?  ┌───────────────────────────┐
│ Fine-tuned   │ ────────────► │ Tools: case lookup,       │
│ LLM (LoRA +  │ ◄──────────── │ legal dictionary,         │
│ GRPO-tuned)  │  tool result  │ limitation calculator     │
└──────┬───────┘               └───────────────────────────┘
       ▼
 Answer + citations  ──►  Gradio / Streamlit UI
```

## Pipeline

| Phase | File | What it does |
|---|---|---|
| 1 | `phase1_prepare.py` | Cleans and formats the Indian Legal Q&A dataset (instruction / output / source) |
| 2 | `phase2_finetune.py` | LoRA/QLoRA fine-tuning of the base LLM |
| 3 | `phase3_rag.py` | History-aware RAG with source citations |
| 4 | `phase4_reward_grpo.py` | Reward model + GRPO reinforcement learning |
| 5 | `phase5_tool_calling.py`, `lawbot_tools.py` | Tool calling (case lookup, legal dictionary, limitation date calculator) |
| 6 | `app.py` | Chat demo UI |

## Tech Stack

| Area | Tools |
|---|---|
| Fine-tuning | PyTorch, Hugging Face Transformers, PEFT (LoRA/QLoRA), TRL |
| RAG | TODO: ChromaDB or FAISS, embedding model name |
| LLM API | Groq |
| UI | Gradio / Streamlit |
| Training | Google Colab (GPU) |

## Results

### Base vs QLoRA (validation questions)

| Model | ROUGE-L | BERTScore-F1 | Section hit rate | Avg words |
|---|---|---|---|---|
| Base Qwen2.5-1.5B | 0.1324 | 0.8451 | **0.6735** | 121.2 |
| LawBot (QLoRA) | **0.3132** | **0.8895** | 0.3469 | 20.6 |


## Demo

[LawBot demo]((https://lawbot-indian-legal-app-kanna-nbqvmpygikcmkb5rm5qcgm.streamlit.app/))

## How to Run

```bash
git clone https://github.com/kannappan1198-svg/lawbot-indian-legal-qa.git
cd lawbot-indian-legal-qa
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# add your GROQ_API_KEY in .env

python app.py
```

Phases 1 to 5 were trained in Google Colab. Fine-tuned adapters are not included because of file size (TODO: add a Hugging Face link if you upload them).

## Dataset

Indian Legal Q&A covering the Constitution, CrPC and IPC (`constitution_qa.json`, `crpc_qa.json`, `ipc_qa.json`). Not redistributed here, so please check the original source's license.

## Author

**Kanna**, M.Tech AI & Data Science, SRMIST
[GitHub](https://github.com/kannappan1198-svg)
