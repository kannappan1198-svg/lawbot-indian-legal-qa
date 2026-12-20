# ============================================================
# LAWBot - Phase 5: Tool Calling Integration (single cell)
# Tools: (1) case lookup  Indian Kanoon / CourtListener
#        (2) legal dictionary  (3) limitation / filing-deadline calculator
# Model: Qwen2.5-1.5B-Instruct + your Phase 4 GRPO adapter (falls back to Phase 2 adapter), from Google Drive.
#
# API keys: Colab left sidebar -> key icon (Secrets) -> add INDIANKANOON_TOKEN and COURTLISTENER_TOKEN,
# switch "Notebook access" ON. Keys are never printed. Without keys the tools still run
# (Indian Kanoon returns a search link; CourtListener tries without a token).
# ============================================================
# Install first (see requirements.txt). In Colab the notebook ran:
#   pip uninstall -y torchao ; pip install peft accelerate python-dateutil requests scikit-learn

import os, re, json, difflib, inspect, datetime as dt
from contextlib import nullcontext
from urllib.parse import quote_plus
import requests, torch
from dateutil import parser as dparser
from dateutil.relativedelta import relativedelta
try:                                   # Colab only; skipped on a normal machine
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ===== 2-6) TOOLS + ROUTER RULES live in lawbot_tools.py =====
from lawbot_tools import *          # noqa: F401,F403  (tools, glossary, calculator, TOOLS, rule_route, ...)
from lawbot_tools import IK_TOKEN, CL_TOKEN

# ===== 1) CONFIG =====
BASE_MODEL     = "Qwen/Qwen2.5-1.5B-Instruct"
ROOT           = os.environ.get("LAWBOT_ROOT", "/content/drive/MyDrive/LawBot_21CSE658T")
PHASE2_ADAPTER = f"{ROOT}/phase2_finetune/lawbot_adapter"
GRPO_ADAPTER   = f"{ROOT}/phase4_rlhf/grpo_adapter"
ADAPTER = GRPO_ADAPTER if os.path.exists(os.path.join(GRPO_ADAPTER, "adapter_config.json")) else PHASE2_ADAPTER
assert os.path.exists(os.path.join(ADAPTER, "adapter_config.json")), f"No adapter found at {ADAPTER}"
print("Using adapter:", ADAPTER)

USE_MODEL_ROUTER = True    # model proposes the tool; rules verify it. False = rules only
INTERACTIVE      = False   # True = chat loop at the end
assert torch.cuda.is_available(), "Select a GPU runtime in Colab."
_major, _minor = torch.cuda.get_device_capability()
DTYPE = torch.bfloat16 if _major >= 8 else torch.float16   # T4 (7.5) -> fp16

print("Indian Kanoon token:", "found" if IK_TOKEN else "missing (link fallback)")
print("CourtListener token:", "found" if CL_TOKEN else "missing (tries anonymous)")

# ===== 7) LOAD MODEL (base + adapter from Drive) =====
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=DTYPE, device_map={"": 0}, trust_remote_code=True)
model = PeftModel.from_pretrained(base, ADAPTER)
if DTYPE == torch.float16:
    for p in model.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)
model.eval()
DEVICE = next(model.parameters()).device

def chat_generate(messages, tools=None, max_new_tokens=300, use_adapter=True):
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    ctx = nullcontext() if use_adapter else model.disable_adapter()   # base model is better at the tool-call format
    with ctx, torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

ROUTER_SYSTEM = "You are LawBot, an Indian legal assistant. Call a tool only when the user asks for a case search, a legal term definition, or a deadline calculation. Otherwise answer without tools."
ANSWER_SYSTEM = ("You are LawBot, an assistant for Indian law. Be concise and accurate. When a tool result is provided, base your "
                 "answer ONLY on it: never invent case names, citations, section numbers or dates. If the tool result has an error "
                 "or no results, say so plainly. If a deadline needs a date you were not given, ask for it.")
DISCLAIMER = "This is general information, not legal advice. Verify dates and citations with official sources."

def parse_tool_call(text):
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        name, args = obj.get("name"), obj.get("arguments", {})
        if isinstance(args, str):
            try: args = json.loads(args)
            except Exception: args = {}
        if name in TOOL_FUNCS and isinstance(args, dict):
            return name, args
    return None

def gate_and_fix(name, args, q):
    """Accept the model's proposed tool only if the question really calls for it; repair arguments from the text."""
    if name == "search_case_law" and CASE_RE.search(q):
        return name, {"query": (args.get("query") or clean_case_query(q) or q),
                      "source": "courtlistener" if US_RE.search(q) else "indiankanoon"}
    if name == "define_legal_term":
        key = dictionary_candidate(q)
        if key:
            return name, {"term": key}
    if name == "calculate_deadline":
        d = extract_date(q)
        if d and DEADLINE_RE.search(q):
            ct = (args.get("claim_type") or "").lower()
            ct = CLAIM_ALIASES.get(ct, ct)
            return name, {"event_date": str(d), "claim_type": ct if ct in LIMITATION_RULES else guess_claim_type(q)}
    return None

def route_query(q):
    if USE_MODEL_ROUTER:
        raw = chat_generate([{"role": "system", "content": ROUTER_SYSTEM}, {"role": "user", "content": q}],
                            tools=TOOLS, max_new_tokens=100, use_adapter=False)
        call = parse_tool_call(raw)
        if call:
            fixed = gate_and_fix(call[0], call[1], q)
            if fixed:
                return fixed[0], fixed[1], "model"
    r = rule_route(q)
    return (r[0], r[1], "rules") if r else (None, {}, "none")

# ===== 8) FULL PIPELINE =====
def lawbot_answer(q, verbose=True):
    name, args, how = route_query(q)
    msgs = [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": q}]
    result = None
    if name:
        result = run_tool(name, args)
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]},
                 {"role": "tool", "content": json.dumps(result, ensure_ascii=False)[:2500]}]
    answer = re.sub(r"<tool_call>.*?</tool_call>", "", chat_generate(msgs, max_new_tokens=300), flags=re.S).strip()
    if verbose:
        print("=" * 78)
        print("QUESTION:", q)
        print(f"ROUTE   : {name or 'no tool'}  (decided by: {how})", json.dumps(args, ensure_ascii=False) if name else "")
        print("ANSWER  :", answer)
        if result is not None:
            print("TOOL OUTPUT (exact, from the tool):")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        print(DISCLAIMER)
    return {"question": q, "tool": name, "args": args, "decided_by": how, "tool_result": result, "answer": answer}

# ===== 9) DEMO =====
_d1 = (dt.date.today() - dt.timedelta(days=10)).isoformat()
_d2 = (dt.date.today() - dt.timedelta(days=20)).strftime("%d/%m/%Y")
DEMO = [
    "What is res judicata?",
    "Define anticipatory bail",
    f"My cheque bounce information was received on {_d1}. What is the deadline to send a legal notice?",
    f"A decree was passed on {_d2}. By when can I file an appeal in the High Court?",
    "Find case law on right to privacy under Article 21",
    "What does Article 21 protect?",
]
for q in DEMO:
    lawbot_answer(q)

# ===== 10) EVALUATE THE TOOL ROUTER (classification: macro-F1) =====
from sklearn.metrics import classification_report, f1_score
TEST_SET = [
 ("Find case law on right to privacy in India", "search_case_law"),
 ("Show me judgments about anticipatory bail", "search_case_law"),
 ("Search Indian Kanoon for cases on cheque bounce under Section 138", "search_case_law"),
 ("Find US cases on freedom of speech from CourtListener", "search_case_law"),
 ("What is res judicata?", "define_legal_term"),
 ("Define anticipatory bail", "define_legal_term"),
 ("Meaning of locus standi", "define_legal_term"),
 ("What does mandamus mean?", "define_legal_term"),
 ("My cheque bounce info was received on 2025-03-10. What is the deadline to send a legal notice?", "calculate_deadline"),
 ("Decree was passed on 12/05/2025. By when can I file an appeal in the High Court?", "calculate_deadline"),
 ("Consumer complaint cause of action arose on 1 June 2025, what is the limitation period?", "calculate_deadline"),
 ("RTI reply received on 2025-08-01, what is the last date for first appeal?", "calculate_deadline"),
 ("What does Article 21 protect?", "none"),
 ("Which article abolishes untouchability?", "none"),
 ("What is the punishment for murder under IPC?", "none"),
 ("Who appoints the Attorney General of India?", "none"),
]
y_true, y_pred, how_count = [], [], {"model": 0, "rules": 0, "none": 0}
for q, exp in TEST_SET:
    name, _, how = route_query(q)
    y_true.append(exp); y_pred.append(name or "none"); how_count[how] += 1
    if (name or "none") != exp:
        print("MISROUTED:", q, "->", name, "(expected", exp + ")")
print(classification_report(y_true, y_pred, zero_division=0))
print("Macro-F1 =", round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3), "| decided by:", how_count)

# ===== 11) OPTIONAL CHAT LOOP =====
if INTERACTIVE:
    while True:
        q = input("\nAsk LawBot (or 'quit'): ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        lawbot_answer(q)