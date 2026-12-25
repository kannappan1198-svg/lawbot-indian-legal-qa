# ⚖️ LawBot: Indian Legal Q&A Assistant

LLM fine-tuning, RAG, tool calling and a deployed app over the **Constitution, IPC and CrPC**.

**Live demo:** (https://lawbot-indian-legal-app-kanna-nbqvmpygikcmkb5rm5qcgm.streamlit.app/)

> ⚠️ Educational project. Not legal advice.

## Live app

```
question → usage limits → tool router ─┬─ glossary / deadline / case search
                                       └─ follow-up rewrite → BM25 → Groq → cited answer
```

The live app runs a hosted model (`openai/gpt-oss-120b` on Groq) so it can be served free.
The fine-tuned Qwen model below belongs to the research pipeline and is **not** what the demo runs.

**Engineering:** pytest, GitHub Actions (test + Docker build), Docker, Streamlit Community Cloud, secrets management, usage limits, route and latency logging.

## Research pipeline (Google Colab)

| Phase | File | What it does |
|---|---|---|
| 1 | `phase1_prepare.py` | Cleans 13,012 Q&A records, 80:20 split by source |
| 2 | `phase2_finetune.py` | QLoRA on Qwen2.5-1.5B-Instruct |
| 3 | `phase3_rag.py` | RAG with MiniLM embeddings and ChromaDB |
| 4 | `phase4_reward_grpo.py` | Reward model and GRPO |
| 5 | `phase5_tool_calling.py` | Case search, legal glossary, deadline calculator |

## Results

### Base vs QLoRA (validation questions)

| Model | ROUGE-L | BERTScore-F1 | Section hit rate | Avg words |
|---|---|---|---|---|
| Base Qwen2.5-1.5B | 0.1324 | 0.8451 | **0.6735** | 121.2 |
| LawBot (QLoRA) | **0.3132** | **0.8895** | 0.3469 | 20.6 |

- Fine-tuning brought answers much closer to the reference wording and made them far shorter.
- **The section hit rate roughly halved.** The tuned model cites the expected Section or Article less often. Shorter answers are a likely reason, but this has not been tested.

### Tool router (16 hand-written questions)

Macro-F1 **1.00** (4 classes, 4 questions each). The live app's rule-only router also routes all 16 correctly. This is a small sanity test, not a measure of real-world accuracy.

## Run it

```bash
cd deploy
pip install -r requirements.txt
export GROQ_API_KEY=your_key    # PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
```

Docker: `docker build -t lawbot .` then `docker run -p 8501:8501 -e GROQ_API_KEY=your_key lawbot`

## Limitations and next steps

- The dataset has gaps: for example, it never mentions Article 21 by number.
- IPC and CrPC were replaced by the BNS and BNSS from 1 July 2024. This project covers the older codes.
- The live app uses keyword search, which can miss reworded questions.
- Next: evaluate retrieval and GRPO on the same questions, and improve section citation.

## Data

Indian Legal Q&A on the Constitution, CrPC and IPC. The cleaned file used by the live app is in `deploy/data/`. Rights remain with the original source.

## Author

**Kanna**, M.Tech AI & Data Science, SRMIST · [GitHub](https://github.com/kannappan1198-svg)
