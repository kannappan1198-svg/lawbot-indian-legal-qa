from pathlib import Path
from streamlit.testing.v1 import AppTest
from lawbot_tools import calculate_deadline, rule_route
from rag import BM25Index

ROOT = Path(__file__).parent.parent


def test_retrieval_finds_right_to_liberty():
    hits = BM25Index(ROOT / "data" / "lawbot_cleaned.jsonl").search("right to life and personal liberty")
    assert "personal liberty" in hits[0]["instruction"].lower()


def test_router():
    assert rule_route("Define anticipatory bail")[0] == "define_legal_term"
    assert rule_route("Find case law on privacy")[0] == "search_case_law"
    assert rule_route("What does Article 21 protect?") is None


def test_cheque_deadline():
    assert calculate_deadline("2025-03-10", "cheque_dishonour")["steps"][0]["date"] == "2025-04-09"


def test_app_answers_glossary_question():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.chat_input[0].set_value("Define anticipatory bail").run()
    assert not app.exception
    assert "Anticipatory Bail" in app.chat_message[-1].markdown[0].value


def test_visitor_and_daily_limits():
    from limits import PER_MINUTE, DailyQuota, allow_visitor
    stamps = []
    assert all(allow_visitor(stamps, now=100) for _ in range(PER_MINUTE))
    assert not allow_visitor(stamps, now=110)
    assert allow_visitor(stamps, now=161)
    quota = DailyQuota(limit=1)
    assert quota.take() and not quota.take()


def test_example_card_works_and_hides():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.button[1].click().run()
    assert not app.exception
    assert not [b for b in app.button if "Decode" in b.label]
