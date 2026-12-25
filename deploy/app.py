"""LawBot: Streamlit UI. Run with: streamlit run app.py"""
import logging, os, time
from pathlib import Path
import streamlit as st

try:  # Streamlit Cloud secrets -> environment variables (before tools read them)
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except Exception:
    pass

from lawbot_tools import rule_route, run_tool
from llm import answer, standalone_question
from rag import BM25Index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("lawbot")
CORPUS = Path(__file__).parent / "data" / "lawbot_cleaned.jsonl"


@st.cache_resource(show_spinner="Indexing legal records…")
def load_index():
    return BM25Index(CORPUS)


def format_tool(name, res):
    """Show tool output exactly, so no model can alter dates or case names."""
    if res.get("error"):
        return res["error"]
    if name == "define_legal_term":
        return f"**{res['term'].title()}**: {res['definition']}"
    if name == "calculate_deadline":
        lines = [f"**{res['claim']}** ({res['basis']})"]
        if "steps" in res:
            lines += [f"- {s['step']}: **{s['date']}** {s.get('status', '')}" for s in res["steps"]]
        else:
            lines.append(f"File by **{res['file_by']}** ({res['status']})")
        return "\n".join(lines + [""] + [f"*{n}*" for n in res["notes"]])
    lines = [f"- [{c['title']}]({c['url']}): {c.get('snippet', '')}" for c in res["results"]]
    if res.get("search_link"):
        lines.append(f"[Search on Indian Kanoon]({res['search_link']})")
    return "\n".join(lines) or "No cases found."


def respond(question, history):
    start, route, records = time.time(), "rag", []
    tool = rule_route(question)
    if tool:
        route = tool[0]
        text = format_tool(route, run_tool(*tool))
    elif not os.environ.get("GROQ_API_KEY"):
        route, text = "no_key", "Add GROQ_API_KEY to the app secrets to enable answers."
    else:
        try:
            query = standalone_question(question, history)
            records = load_index().search(query)
            text = answer(query, records) if records else "No matching records found."
        except Exception as exc:
            log.error("error=%s", type(exc).__name__)
            route, text = "error", "The answer service is busy or unavailable. Try again in a minute."
    log.info("route=%s latency=%.2fs", route, time.time() - start)
    return text, records


st.set_page_config(page_title="LawBot: Indian legal Q&A", page_icon="⚖️")
st.title("⚖️ LawBot")
st.caption("Ask about the Constitution, IPC and CrPC, define a legal term, or work out a filing deadline. "
           "Educational use only, not legal advice.")
history = st.session_state.setdefault("history", [])
for message in history:
    st.chat_message(message["role"]).markdown(message["content"])

examples = ["What is the right to life and personal liberty?", "Define anticipatory bail",
            "Cheque bounce memo received on 2026-12-01. What is the deadline?"]
picked = None
slot = st.empty()
if not history:
    with slot.container():
        for example in examples:
            if st.button(example):
                picked = example

question = st.chat_input("Ask a legal question") or picked
if question:
    slot.empty()
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching…"):
            text, records = respond(question, history)
        st.markdown(text)
        if records:
            with st.expander("Sources"):
                for i, r in enumerate(records, 1):
                    st.markdown(f"**[{i}] {r['source']}**: {r['instruction']}  \n{r['output']}")
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
