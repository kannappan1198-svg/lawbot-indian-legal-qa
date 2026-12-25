"""
LawBot - shared tool layer (used by phase5_tool_calling.py and app.py)

  1. search_case_law   Indian Kanoon / CourtListener lookup
  2. define_legal_term built-in legal glossary
  3. calculate_deadline limitation / filing-deadline calculator
  + the rule-based router that decides which tool a question needs.

API keys are read from the environment (or Colab Secrets):
  INDIANKANOON_TOKEN, COURTLISTENER_TOKEN  - optional, never printed.
"""
import os, re, json, difflib, inspect, datetime as dt
from urllib.parse import quote_plus
import requests
from dateutil import parser as dparser
from dateutil.relativedelta import relativedelta


def get_secret(name):
    try:
        from google.colab import userdata
        v = userdata.get(name)
        if v:
            return v
    except Exception:
        pass
    return os.environ.get(name)


IK_TOKEN = get_secret("INDIANKANOON_TOKEN")
CL_TOKEN = get_secret("COURTLISTENER_TOKEN")

# ===== 2) TOOL 1: CASE LAW LOOKUP =====
def _strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()

def search_case_law(query, source="indiankanoon", max_results=3):
    """Search case law. source = 'indiankanoon' (Indian cases) or 'courtlistener' (US cases)."""
    source = (source or "indiankanoon").lower().replace(" ", "")
    try:
        max_results = max(1, min(int(max_results), 5))
    except Exception:
        max_results = 3
    try:
        if source == "courtlistener":
            headers = {"Authorization": f"Token {CL_TOKEN}"} if CL_TOKEN else {}
            r = requests.get("https://www.courtlistener.com/api/rest/v4/search/",
                             params={"q": query, "type": "o", "order_by": "score desc"},
                             headers=headers, timeout=25)
            if r.status_code in (401, 403):
                return {"source": "CourtListener", "query": query, "results": [],
                        "error": "CourtListener needs an API token (add COURTLISTENER_TOKEN in Colab Secrets)."}
            r.raise_for_status()
            results = []
            for d in r.json().get("results", [])[:max_results]:
                snippet = ""
                if d.get("opinions"):
                    snippet = _strip_html(d["opinions"][0].get("snippet", ""))
                results.append({
                    "title": d.get("caseName"), "court": d.get("court"), "date": d.get("dateFiled"),
                    "citation": ", ".join(d.get("citation") or []),
                    "url": "https://www.courtlistener.com" + (d.get("absolute_url") or ""),
                    "snippet": snippet[:300]})
            return {"source": "CourtListener (US case law)", "query": query, "results": results}

        link = "https://indiankanoon.org/search/?formInput=" + quote_plus(query)
        if not IK_TOKEN:
            return {"source": "Indian Kanoon", "query": query, "results": [], "search_link": link,
                    "note": "No Indian Kanoon API token set, so here is the search link instead."}
        r = requests.post("https://api.indiankanoon.org/search/",
                          params={"formInput": query, "pagenum": 0},
                          headers={"Authorization": f"Token {IK_TOKEN}"}, timeout=25)
        r.raise_for_status()
        results = []
        for d in r.json().get("docs", [])[:max_results]:
            results.append({
                "title": _strip_html(d.get("title")), "court": d.get("docsource"),
                "url": f"https://indiankanoon.org/doc/{d.get('tid')}/",
                "snippet": _strip_html(d.get("headline"))[:300]})
        return {"source": "Indian Kanoon", "query": query, "results": results, "search_link": link}
    except Exception as e:
        return {"source": source, "query": query, "results": [], "error": f"Lookup failed: {e}"}

# ===== 3) TOOL 2: LEGAL DICTIONARY =====
LEGAL_TERMS = {
 "fir": "First Information Report: the written record of information about a cognizable offence given to the police, which sets the criminal investigation in motion (Section 154 CrPC).",
 "bail": "Temporary release of an accused person from custody, usually on a bond or conditions, while the case is pending.",
 "anticipatory bail": "Bail granted in advance to a person who fears arrest for a non-bailable offence (Section 438 CrPC; Section 482 BNSS).",
 "cognizable offence": "An offence for which the police may arrest without a warrant and start investigation without a magistrate's order.",
 "non-cognizable offence": "An offence for which the police generally need a magistrate's order to investigate and cannot arrest without a warrant.",
 "bailable offence": "An offence in which the accused can claim bail as a matter of right.",
 "non-bailable offence": "An offence in which bail is at the court's discretion and is not a matter of right.",
 "writ": "A formal written order issued by the Supreme Court (Article 32) or a High Court (Article 226) to enforce rights or direct public authorities.",
 "habeas corpus": "A writ requiring a detained person to be produced before the court so the legality of the detention can be examined.",
 "mandamus": "A writ commanding a public authority to perform a public legal duty.",
 "certiorari": "A writ quashing an order of a lower court or tribunal that acted without jurisdiction, in excess of it, or with a legal error.",
 "prohibition": "A writ forbidding a lower court or tribunal from exceeding its jurisdiction.",
 "quo warranto": "A writ asking by what authority a person holds a public office.",
 "injunction": "A court order requiring a party to do, or refrain from doing, a specific act.",
 "plaintiff": "The person who files a civil suit.",
 "defendant": "The person against whom a civil suit is filed.",
 "petitioner": "The person who files a petition (for example a writ petition) before a court.",
 "respondent": "The person against whom a petition or appeal is filed.",
 "appellant": "The person who files an appeal against a decision.",
 "affidavit": "A written statement of facts sworn or affirmed before an authorised officer, used as evidence.",
 "summons": "A court's formal notice requiring a person to appear or to produce documents.",
 "warrant": "A court-issued order authorising arrest, search or seizure.",
 "ex parte": "Done or decided in the absence of one of the parties.",
 "res judicata": "A matter finally decided by a competent court cannot be litigated again between the same parties (Section 11 CPC).",
 "locus standi": "The legal standing of a person to bring a case before a court.",
 "sub judice": "Under judicial consideration, meaning the matter is pending before a court.",
 "stare decisis": "The principle that courts follow precedents set by earlier decisions.",
 "ratio decidendi": "The legal principle on which a judgment is based; the binding part of a precedent.",
 "obiter dicta": "Remarks in a judgment that are not essential to the decision; persuasive but not binding.",
 "jurisdiction": "The legal authority of a court to hear and decide a case, by subject matter, territory or value.",
 "cause of action": "The set of facts that gives a person the right to sue.",
 "limitation": "The time within which legal proceedings must be started (Limitation Act, 1963); after it expires the remedy is barred.",
 "decree": "The formal expression of a civil court's adjudication that conclusively determines the rights of the parties (Section 2(2) CPC).",
 "tort": "A civil wrong, other than breach of contract, that causes harm and gives a right to damages.",
 "negligence": "Failure to take the care a reasonable person would take, causing harm to another.",
 "mens rea": "The guilty mind: the mental element (intention, knowledge or recklessness) required for many crimes.",
 "actus reus": "The guilty act: the physical element of a crime.",
 "culpable homicide": "Causing death with the intention or knowledge that the act is likely to cause death (Section 299 IPC).",
 "murder": "Culpable homicide that meets the stricter intention or knowledge conditions in Section 300 IPC.",
 "indemnity": "A promise to compensate another for loss caused by the promisor or by another person (Section 124, Indian Contract Act).",
 "power of attorney": "A written authority by which one person authorises another to act on their behalf.",
 "lien": "A right to keep another's property until a debt or obligation is paid.",
 "mortgage": "Transfer of an interest in specific immovable property as security for a loan.",
 "caveat": "A notice lodged in court so that no order is passed against the lodger without hearing them (Section 148A CPC).",
 "suo motu": "Action taken by a court on its own initiative, without a petition from a party.",
 "public interest litigation": "A case brought in a court to protect the interest of the public or a section of it rather than a private right.",
 "void": "Having no legal effect from the beginning.",
 "voidable": "Valid until the party entitled to do so chooses to cancel it.",
 "contempt of court": "Disobedience of a court order or an act that lowers the authority of the court or interferes with justice.",
 "perjury": "Deliberately giving false evidence on oath in a judicial proceeding.",
 "charge sheet": "The final report filed by the police after investigation (Section 173 CrPC).",
 "cognizance": "A court's formal act of taking notice of an offence in order to proceed with it.",
 "remand": "Sending an accused person back into custody (police or judicial) by a magistrate order.",
 "parole": "Temporary release of a convicted prisoner for a specific reason, with the sentence continuing.",
 "probation": "Release of an offender on good conduct instead of imprisonment, under supervision.",
}
TERM_ALIASES = {
 "pil": "public interest litigation", "first information report": "fir", "writ petition": "writ",
 "anticipatory bail": "anticipatory bail", "habeas": "habeas corpus", "sue motu": "suo motu",
 "res-judicata": "res judicata", "limitation period": "limitation", "culpable homicide not amounting to murder": "culpable homicide",
 "cognisable offence": "cognizable offence", "non cognizable offence": "non-cognizable offence",
 "non bailable offence": "non-bailable offence", "chargesheet": "charge sheet", "poa": "power of attorney",
}

def find_term_key(term):
    t = re.sub(r"\s+", " ", (term or "").lower().strip().strip("\"'"))
    if t in LEGAL_TERMS: return t
    if t in TERM_ALIASES: return TERM_ALIASES[t]
    if t.endswith("s") and t[:-1] in LEGAL_TERMS: return t[:-1]
    pool = list(LEGAL_TERMS) + list(TERM_ALIASES)
    m = difflib.get_close_matches(t, pool, n=1, cutoff=0.85)
    if m:
        return m[0] if m[0] in LEGAL_TERMS else TERM_ALIASES[m[0]]
    return None

def define_legal_term(term):
    """Explain a legal term in plain words."""
    key = find_term_key(term)
    if key:
        return {"term": key, "definition": LEGAL_TERMS[key], "source": "LawBot built-in glossary"}
    sugg = difflib.get_close_matches((term or "").lower(), list(LEGAL_TERMS), n=3, cutoff=0.5)
    return {"term": term, "error": "Term not found in the built-in glossary.", "suggestions": sugg}

# ===== 4) TOOL 3: LIMITATION / FILING-DEADLINE CALCULATOR =====
# Periods from the Limitation Act 1963 and other statutes. Informational: always verify against the Act.
LIMITATION_RULES = {
 "civil_suit_general":            dict(years=3,  label="General civil suit (residual)", basis="Limitation Act 1963, Art. 113"),
 "money_recovery":                dict(years=3,  label="Suit for recovery of money", basis="Limitation Act 1963, Schedule (3 years for most money claims)"),
 "breach_of_contract":            dict(years=3,  label="Suit for compensation for breach of contract", basis="Limitation Act 1963, Art. 55"),
 "specific_performance":          dict(years=3,  label="Suit for specific performance", basis="Limitation Act 1963, Art. 54"),
 "possession_immovable_property": dict(years=12, label="Suit for possession of immovable property", basis="Limitation Act 1963, Art. 65"),
 "execution_of_decree":           dict(years=12, label="Application to execute a decree", basis="Limitation Act 1963, Art. 136"),
 "appeal_to_high_court":          dict(days=90,  label="Appeal to the High Court from a decree/order of a lower court", basis="Limitation Act 1963, Art. 116(a)"),
 "appeal_to_other_court":         dict(days=30,  label="Appeal to a court other than the High Court", basis="Limitation Act 1963, Art. 116(b)"),
 "consumer_complaint":            dict(years=2,  label="Consumer complaint", basis="Consumer Protection Act 2019, Sec. 69"),
 "rti_first_appeal":              dict(days=30,  label="RTI first appeal", basis="RTI Act 2005, Sec. 19(1)"),
 "cheque_dishonour":              dict(days=30,  label="Cheque dishonour (Sec. 138 NI Act) notice and complaint", basis="Negotiable Instruments Act 1881, Secs. 138 and 142"),
}
CLAIM_ALIASES = {
 "civil_suit": "civil_suit_general", "suit": "civil_suit_general", "money_suit": "money_recovery",
 "recovery_of_money": "money_recovery", "cheque_bounce": "cheque_dishonour", "section_138": "cheque_dishonour",
 "appeal_high_court": "appeal_to_high_court", "appeal": "appeal_to_other_court", "consumer": "consumer_complaint",
 "rti": "rti_first_appeal", "contract_breach": "breach_of_contract", "execution": "execution_of_decree",
}

def parse_date(s):
    s = str(s).strip()
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", s):
        return dparser.parse(s, yearfirst=True, dayfirst=False).date()
    return dparser.parse(s, dayfirst=True).date()

_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_PATTERNS = [
    r"\b\d{4}-\d{1,2}-\d{1,2}\b",
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MON}\.?,?\s+\d{{4}}\b",
    rf"\b{_MON}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",
]
def extract_date(text):
    for pat in DATE_PATTERNS:
        m = re.search(pat, text or "", flags=re.I)
        if m:
            try:
                return parse_date(m.group(0))
            except Exception:
                continue
    return None

def _add_period(start, days=0, months=0, years=0):
    # Day of the event is excluded (Limitation Act s.12), so N days from the event ends on event + N days.
    return start + relativedelta(days=days, months=months, years=years)

def _roll_if_closed(d):
    while d.weekday() == 6:        # Sunday: court closed -> next working day (Limitation Act s.4)
        d += dt.timedelta(days=1)
    return d

def _status(d, today):
    left = (d - today).days
    return {"days_remaining": left, "status": "EXPIRED" if left < 0 else ("DUE TODAY" if left == 0 else f"{left} days left")}

def calculate_deadline(event_date, claim_type=None, days=0, months=0, years=0):
    """Compute a limitation / filing deadline from an event date (YYYY-MM-DD)."""
    try:
        start = parse_date(event_date)
    except Exception:
        return {"error": f"Could not read the date '{event_date}'. Use YYYY-MM-DD."}
    today = dt.date.today()
    ct = (claim_type or "").strip().lower().replace(" ", "_").replace("-", "_")
    ct = CLAIM_ALIASES.get(ct, ct)
    notes = ["Day of the event is excluded (Limitation Act s.12); time spent obtaining certified copies is also excluded for appeals.",
             "If the last day is a Sunday the period is extended to the next working day (s.4); check court holidays and vacations.",
             "Informational only - verify against the Act and consult an advocate."]

    if ct == "cheque_dishonour":
        notice_by = _add_period(start, days=30)
        pay_by = _add_period(notice_by, days=15)
        complaint_by = _roll_if_closed(_add_period(pay_by, months=1))
        return {"claim": LIMITATION_RULES[ct]["label"], "basis": LIMITATION_RULES[ct]["basis"],
                "event_date": str(start) + " (date you received the bank's dishonour information)",
                "steps": [
                    {"step": "Send written demand notice to the drawer (latest date, 30 days)", "date": str(notice_by), **_status(notice_by, today)},
                    {"step": "Drawer's 15-day payment window ends (worst case, if notice sent on the last day)", "date": str(pay_by)},
                    {"step": "File the criminal complaint within one month after that (latest date)", "date": str(complaint_by), **_status(complaint_by, today)}],
                "notes": ["If you sent the notice earlier, recompute from the actual notice date: payment window = notice receipt + 15 days, complaint = +1 month."] + notes}

    if ct in LIMITATION_RULES:
        rule = LIMITATION_RULES[ct]
        d, m, y = rule.get("days", 0), rule.get("months", 0), rule.get("years", 0)
        label, basis = rule["label"], rule["basis"]
    else:
        try:
            d, m, y = int(days or 0), int(months or 0), int(years or 0)
        except Exception:
            return {"error": "days, months and years must be whole numbers."}
        if d == m == y == 0:
            return {"error": "Unknown claim_type and no custom period given.", "supported_claim_types": sorted(LIMITATION_RULES)}
        label, basis = "Custom period", "User-specified period"
    last_day = _add_period(start, days=d, months=m, years=y)
    file_by = _roll_if_closed(last_day)
    out = {"claim": label, "basis": basis, "event_date": str(start),
           "period": ", ".join(f"{v} {u}" for v, u in ((y, "year(s)"), (m, "month(s)"), (d, "day(s)")) if v),
           "last_day": f"{last_day} ({last_day.strftime('%A')})"}
    if file_by != last_day:
        out["extended_to"] = f"{file_by} ({file_by.strftime('%A')}) because the last day is a Sunday"
    out.update({"file_by": str(file_by), **_status(file_by, today), "notes": notes})
    return out

# ===== 5) TOOL REGISTRY (JSON schema for the chat template) =====
TOOLS = [
 {"type": "function", "function": {
   "name": "search_case_law",
   "description": "Search court judgments / case law. Use 'indiankanoon' for Indian cases and 'courtlistener' for US cases.",
   "parameters": {"type": "object", "properties": {
       "query": {"type": "string", "description": "Search keywords, e.g. 'right to privacy Article 21'"},
       "source": {"type": "string", "enum": ["indiankanoon", "courtlistener"]}},
     "required": ["query"]}}},
 {"type": "function", "function": {
   "name": "define_legal_term",
   "description": "Explain the meaning of a legal term such as 'res judicata' or 'anticipatory bail'.",
   "parameters": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]}}},
 {"type": "function", "function": {
   "name": "calculate_deadline",
   "description": "Compute a limitation period or filing deadline from an event date.",
   "parameters": {"type": "object", "properties": {
       "event_date": {"type": "string", "description": "Date of the event, YYYY-MM-DD"},
       "claim_type": {"type": "string", "enum": sorted(LIMITATION_RULES)},
       "days": {"type": "integer"}, "months": {"type": "integer"}, "years": {"type": "integer"}},
     "required": ["event_date"]}}},
]
TOOL_FUNCS = {"search_case_law": search_case_law, "define_legal_term": define_legal_term, "calculate_deadline": calculate_deadline}

def run_tool(name, args):
    fn = TOOL_FUNCS[name]
    allowed = set(inspect.signature(fn).parameters)
    try:
        return fn(**{k: v for k, v in (args or {}).items() if k in allowed})
    except Exception as e:
        return {"error": f"Tool '{name}' failed: {e}"}

# ===== 6) ROUTER: model proposes, rules verify =====
CASE_RE = re.compile(r"\b(case law|case laws|judg(?:e)?ments?|precedents?|landmark cases?|find cases?|search cases?|"
                     r"cases? (?:on|about|related to|regarding|involving)|indian ?kanoon|courtlistener)\b", re.I)
DEADLINE_RE = re.compile(r"\b(limitation|deadline|time limit|last date|by when|due date|expire|expiry|how many days|how long|"
                         r"period (?:for|to)|within what time|file (?:an? )?(?:appeal|complaint|suit|case))\b", re.I)
US_RE = re.compile(r"(?i:\b(?:american|united states|courtlistener|usa)\b)|\bU\.?S\.?\b")

def dictionary_candidate(q):
    s = q.strip().rstrip("?.! ").lower()
    pats = [r"^(?:define|definition of|meaning of|what is the meaning of|what does|explain(?: the term)?|what do you mean by|what is meant by)\s+(?:a |an |the )?(.+?)(?:\s+mean)?$",
            r"^what (?:is|are)\s+(?:a |an |the )?(.+)$"]
    for p in pats:
        m = re.match(p, s)
        if m:
            cand = m.group(1).strip().strip("\"'")
            if len(cand.split()) <= 4:
                key = find_term_key(cand)
                if key:
                    return key
    return None

def guess_claim_type(q):
    ql = q.lower()
    rules = [(r"cheque|check bounce|dishonou?r|section 138|negotiable instrument", "cheque_dishonour"),
             (r"consumer", "consumer_complaint"), (r"\brti\b|right to information", "rti_first_appeal"),
             (r"execut\w* (?:of )?(?:a |the )?decree", "execution_of_decree"),
             (r"appeal.*high court|high court.*appeal", "appeal_to_high_court"),
             (r"\bappeal", "appeal_to_other_court"), (r"specific performance", "specific_performance"),
             (r"breach", "breach_of_contract"), (r"possession|immovable|property", "possession_immovable_property"),
             (r"recover|recovery|loan|money|debt", "money_recovery")]
    for pat, ct in rules:
        if re.search(pat, ql):
            return ct
    return "civil_suit_general"

def clean_case_query(q):
    q = re.sub(r"(?i)^(please\s+)?(can you\s+)?(find|search( for)?|show me|give me|look up|get me)\s+", "", q.strip())
    q = re.sub(r"(?i)\b(indian ?kanoon|courtlistener)\b", " ", q)
    q = re.sub(r"\s+", " ", q).strip(" ?.!")
    q = re.sub(r"(?i)^(for|on|about)\s+", "", q)
    q = re.sub(r"(?i)^(us|u\.s\.|american)\s+", "", q)
    q = re.sub(r"(?i)^(case law|cases?|judg(?:e)?ments?)\s+(on|about|related to|regarding|involving)\s+", "", q)
    q = re.sub(r"(?i)\s+(for|from|in)$", "", q)
    return q.strip()

def rule_route(q):
    d = extract_date(q)
    if d and DEADLINE_RE.search(q):
        return "calculate_deadline", {"event_date": str(d), "claim_type": guess_claim_type(q)}
    key = dictionary_candidate(q)
    if key:
        return "define_legal_term", {"term": key}
    if CASE_RE.search(q):
        return "search_case_law", {"query": clean_case_query(q) or q, "source": "courtlistener" if US_RE.search(q) else "indiankanoon"}
    return None
