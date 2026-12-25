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
from limits import MAX_CHARS, DailyQuota, allow_visitor
from llm import answer, standalone_question
from rag import BM25Index

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("lawbot")
CORPUS = Path(__file__).parent / "data" / "lawbot_cleaned.jsonl"


@st.cache_resource(show_spinner="Indexing legal records…")
def load_index():
    return BM25Index(CORPUS)


@st.cache_resource
def daily_quota():
    return DailyQuota()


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
    elif not daily_quota().take():
        route, text = "quota", "Today's free AI answers are used up. The glossary and deadline calculator still work."
    else:
        try:
            query = standalone_question(question, history)
            records = load_index().search(query)
            text = answer(query, records) if records else "No matching records found."
        except Exception as exc:
            log.error("error=%s", type(exc).__name__)
            route, text = "error", "The answer service is busy or unavailable. Try again in a minute."
    log.info("route=%s latency=%.2fs", route, time.time() - start)
    return text, records, route


st.set_page_config(page_title="LawBot: Indian legal Q&A", page_icon="⚖️")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#3b0d18,#6d1f2f);color:#fbf3e4;padding:28px 30px;
 border-radius:14px;border-bottom:5px solid #c9a24b;margin-bottom:18px}
.hero h1{font-family:Georgia,serif;font-size:2.4rem;margin:0;padding:0;color:#fbf3e4}
.hero p{margin:8px 0 0;opacity:.9}
.hero span{display:inline-block;margin:14px 6px 0 0;padding:3px 12px;border:1px solid #c9a24b;
 border-radius:20px;font-size:.8rem;color:#f0d696}
.st-key-cards button{min-height:118px;border:1px solid #c9a24b;border-top:5px solid #c9a24b;border-radius:10px}
.st-key-cards button:hover{transform:translateY(-3px);transition:.15s}
[data-testid="stChatMessage"]{border-left:3px solid #c9a24b;border-radius:8px}
</style>
<div class="hero"><h1>⚖️ LawBot</h1>
<p>Your pocket guide to the Constitution, IPC and CrPC.</p>
<span>Cited answers</span><span>Legal glossary</span><span>Deadline calculator</span></div>""",
            unsafe_allow_html=True)

BADGES = {"rag": "📚 Searched the records", "define_legal_term": "📖 Glossary",
          "calculate_deadline": "⏳ Deadline calculator", "search_case_law": "🏛️ Case search"}
CARDS = [("📜 **Know your rights**  \nRight to life and liberty", "What is the right to life and personal liberty?"),
         ("📖 **Decode a term**  \nAnticipatory bail", "Define anticipatory bail"),
         ("⏳ **Beat the deadline**  \nA bounced cheque", "Cheque bounce memo received on 2026-12-01. What is the deadline?")]

history = st.session_state.setdefault("history", [])
stamps = st.session_state.setdefault("stamps", [])

with st.sidebar:
    st.subheader("How it works")
    st.markdown("1. Your question is routed to a tool or to search\n"
                "2. Matching records are retrieved\n3. The answer cites them")
    meter = st.empty()
    if history and st.button("🗑️ Clear chat"):
        history.clear()
        st.rerun()
    st.caption("Educational use only, not legal advice. Don't enter personal or confidential details.")

for message in history:
    with st.chat_message(message["role"]):
        if message.get("badge"):
            st.caption(message["badge"])
        st.markdown(message["content"])

picked = None
slot = st.empty()
if not history:
    with slot.container(key="cards"):
        for column, (label, example) in zip(st.columns(3), CARDS):
            if column.button(label, use_container_width=True):
                picked = example

question = st.chat_input("Ask a legal question", max_chars=MAX_CHARS) or picked
if question:
    slot.empty()
    if not allow_visitor(stamps):
        st.warning("Too many questions in a minute. Please wait a little and try again.")
    else:
        st.chat_message("user").markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching…"):
                text, records, route = respond(question[:MAX_CHARS], history)
            badge = BADGES.get(route, "")
            if badge:
                st.caption(badge)
            st.markdown(text)
            if records:
                with st.expander("Sources"):
                    for i, r in enumerate(records, 1):
                        st.markdown(f"**[{i}] {r['source']}**: {r['instruction']}  \n{r['output']}")
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": text, "badge": badge}]

meter.progress(daily_quota().left() / daily_quota().limit,
               text=f"AI answers left today: {daily_quota().left()}")
