# ⚖️ LawBot: Indian Legal Q&A Assistant

> Educational project. Not legal advice.

**Live demo:** add your Streamlit link

## Two versions

| | Live demo | Research pipeline (Colab) |
|---|---|---|
| Model | Groq `openai/gpt-oss-120b` | Qwen2.5-1.5B + LoRA + GRPO |
| Retrieval | BM25 keyword search | MiniLM embeddings + ChromaDB |
| Code | `app.py`, `rag.py`, `llm.py` | `phase1` to `phase5` |

The live demo uses a hosted model so that it can run at no cost.

```
question -> tool router -> glossary / deadline / case search
                       └-> follow-up rewrite -> BM25 -> Groq -> answer + sources
```

## Run

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key      # Windows PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
```

Docker: `docker build -t lawbot .` then `docker run -p 8501:8501 -e GROQ_API_KEY=your_key lawbot`

## Known limits
The dataset does not cover every provision (for example, it never mentions Article 21 by number).

## Results (fine-tuned model)
Add your Phase 2-4 scores and a link to the Colab demo video.
