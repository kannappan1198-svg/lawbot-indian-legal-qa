# ============================================================
# LAWBot - Phase 4: Reward Model + GRPO
# Colab, GPU runtime.
# Install first (see requirements.txt). In Colab the notebook ran:
#   pip uninstall -y torchao
#   pip install -U trl transformers datasets accelerate peft bitsandbytes
# then restarted the session once before running this script.
# ============================================================

import os, json, random, gc, csv
import torch
try:                                   # Colab only; skipped on a normal machine
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)
from peft import PeftModel, LoraConfig
from trl import RewardTrainer, RewardConfig, GRPOTrainer, GRPOConfig

# -------------------- CONFIG --------------------
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

ROOT = os.environ.get("LAWBOT_ROOT", "/content/drive/MyDrive/LawBot_21CSE658T")
PHASE2_ADAPTER = f"{ROOT}/phase2_finetune/lawbot_adapter"
OUT_DIR = f"{ROOT}/phase4_rlhf"
os.makedirs(OUT_DIR, exist_ok=True)

PREF_FILE   = os.path.join(OUT_DIR, "lawbot_preferences.jsonl")
REWARD_DIR  = os.path.join(OUT_DIR, "reward_model")
GRPO_DIR    = os.path.join(OUT_DIR, "grpo_adapter")
COMPARE_CSV = os.path.join(OUT_DIR, "before_after_comparison.csv")

assert torch.cuda.is_available(), "Select a GPU runtime in Colab."
assert os.path.isdir(PHASE2_ADAPTER), "Phase 2 adapter folder not found. Update PHASE2_ADAPTER."

# bf16 needs compute capability 8.0+ (A100/L4/H100). T4 = 7.5 -> fp16.
_major, _minor = torch.cuda.get_device_capability()
USE_BF16 = _major >= 8
DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
USE_FP16_AMP = not USE_BF16   # if dtype errors persist, set this to False (slower, but no grad scaler)

def force_dtypes(model):
    """Trainable weights -> float32. Any other bf16 weights -> fp16 (when GPU lacks bf16).
    Call right before trainer.train(), after the trainer has built its final model."""
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
        elif (not USE_BF16) and p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)
    bad = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    print("force_dtypes: trainable non-fp32 params left:", len(bad))

print("GPU:", torch.cuda.get_device_name(0), f"(compute capability {_major}.{_minor})")
print("Using", "bf16" if USE_BF16 else "fp16")

try:
    with open(os.path.join(PHASE2_ADAPTER, "adapter_config.json")) as f:
        adapter_base = json.load(f).get("base_model_name_or_path")
    print("Phase 2 adapter was trained on:", adapter_base)
    if adapter_base != BASE_MODEL:
        print("WARNING: differs from BASE_MODEL. If it is an Unsloth 4-bit variant, "
              "it normally still loads on the full-precision base, but check outputs.")
except FileNotFoundError:
    print("adapter_config.json not found in PHASE2_ADAPTER - check the folder.")

# ONE prompt format used by the reward model, GRPO and the final comparison
PROMPT_TMPL = (
    "Answer the legal question accurately. If unsure, say so. "
    "Do not invent legal citations.\nQuestion: {q}\nAnswer:"
)
def make_prompt(q):
    return PROMPT_TMPL.format(q=q)

# -------------------- 1) PREFERENCE DATA (30 pairs) --------------------
# (question, chosen = correct, rejected = flawed). Verify chosen answers against
# the Constitution of India before reporting results.
seed_pairs = [
("What does Article 14 provide?",
 "Article 14 guarantees equality before the law and equal protection of the laws within India.",
 "Article 14 guarantees equality before the law, but only to citizens of India, not to other persons."),
("What does Article 19(1)(a) protect?",
 "Article 19(1)(a) protects citizens' freedom of speech and expression, subject to constitutionally permitted restrictions.",
 "Article 19(1)(a) gives every person an unrestricted right to say anything, with no legal limits."),
("What does Article 21 say?",
 "Article 21 protects life and personal liberty. A person may be deprived of them only according to procedure established by law.",
 "Article 21 protects life and liberty, and in Maneka Gandhi v. Union of India (1985) the Court held that no law can ever restrict it."),
("What is Article 32 associated with?",
 "Article 32 provides a right to move the Supreme Court for enforcement of Fundamental Rights.",
 "Article 32 gives a right to move the Supreme Court for any ordinary civil dispute between private parties."),
("What does Article 17 abolish?",
 "Article 17 abolishes untouchability and forbids its practice in any form.",
 "Article 17 abolishes untouchability but permits it where it is part of a religious custom."),
("What does Article 25 protect?",
 "Article 25 protects freedom of conscience and the freedom to profess, practise and propagate religion, subject to constitutional limits.",
 "Article 25 guarantees that religious practices can never be regulated by law."),
("What is Article 15 broadly about?",
 "Article 15 prohibits specified forms of discrimination by the State on grounds including religion, race, caste, sex or place of birth, subject to its clauses.",
 "Article 15 sets the term of office for the President."),
("What does Article 16 address?",
 "Article 16 concerns equality of opportunity in matters of public employment, subject to its provisions.",
 "Article 16 guarantees equal property ownership in every private transaction."),
("What does Article 20 protect?",
 "Article 20 provides protections in respect of conviction for offences, including protections against retrospective criminal punishment, double jeopardy and compelled self-incrimination, as specified in the Article.",
 "Article 20 guarantees free primary education."),
("What is Article 22 concerned with?",
 "Article 22 provides certain protections concerning arrest and detention, with specific provisions and exceptions.",
 "Article 22 describes the procedure for amending the Constitution."),
("What does Article 23 prohibit?",
 "Article 23 prohibits traffic in human beings, begar and other similar forms of forced labour, subject to its text.",
 "Article 23 prohibits all forms of taxation."),
("What does Article 24 prohibit?",
 "Article 24 prohibits employment of children below the specified age in factories, mines or other hazardous employment as stated in the Article.",
 "Article 24 guarantees adult suffrage."),
("What does Article 39A promote?",
 "Article 39A directs the State to promote equal justice and provide free legal aid through suitable legislation or schemes.",
 "Article 39A establishes the office of the Prime Minister."),
("What does Article 40 concern?",
 "Article 40 directs the State to organise village panchayats and endow them with powers needed to function as units of self-government.",
 "Article 40 creates the Supreme Court."),
("What does Article 44 direct?",
 "Article 44 directs the State to endeavour to secure a Uniform Civil Code for citizens throughout India.",
 "Article 44 requires courts to enforce a Uniform Civil Code immediately against every citizen."),
("What does Article 51A describe?",
 "Article 51A lists Fundamental Duties of citizens.",
 "Article 51A lists the powers of the Governor."),
("What does Article 52 establish?",
 "Article 52 provides that there shall be a President of India.",
 "Article 52 establishes the office of Chief Justice of India."),
("What does Article 74 provide?",
 "Article 74 provides for a Council of Ministers, with the Prime Minister at its head, to aid and advise the President, as specified in the Article.",
 "Article 74 says the President may ignore the Council of Ministers at his own discretion in all matters."),
("What does Article 76 concern?",
 "Article 76 provides for the Attorney-General for India.",
 "Article 76 provides for the Comptroller and Auditor General."),
("What does Article 79 establish?",
 "Article 79 provides for Parliament, consisting of the President and two Houses as described in the Constitution.",
 "Article 79 establishes the state legislative assemblies."),
("What is Article 110 about?",
 "Article 110 defines a Money Bill and specifies the matters that fall within that definition.",
 "Article 110 defines a constitutional amendment bill."),
("What does Article 123 empower?",
 "Article 123 concerns the President's power to promulgate ordinances when Parliament is not in session, subject to constitutional conditions.",
 "Article 123 allows the President to permanently replace Parliament."),
("What does Article 148 establish?",
 "Article 148 provides for the Comptroller and Auditor General of India.",
 "Article 148 establishes the Finance Commission."),
("What does Article 280 concern?",
 "Article 280 provides for a Finance Commission, including its constitution by the President at the specified intervals.",
 "Article 280 establishes the Supreme Court's appellate jurisdiction."),
("What does Article 324 concern?",
 "Article 324 vests superintendence, direction and control of elections in the Election Commission, subject to the Constitution.",
 "Article 324 gives election control to the Reserve Bank of India."),
("What does Article 368 concern?",
 "Article 368 sets out Parliament's power and procedure to amend the Constitution, subject to constitutional limits recognized by law.",
 "Article 368 allows any person to amend the Constitution without a parliamentary process."),
("What is the Preamble?",
 "The Preamble introduces the Constitution and states its broad ideals, including justice, liberty, equality and fraternity.",
 "The Preamble is a schedule listing every criminal offence."),
("What is a Fundamental Right?",
 "A Fundamental Right is a right guaranteed in Part III of the Constitution; its scope and enforceability depend on the relevant provisions.",
 "A Fundamental Right is any benefit announced by a private company."),
("What is a writ petition in this context?",
 "A writ petition is a proceeding seeking a writ or other constitutional remedy from a court with jurisdiction, including under Articles 32 or 226.",
 "A writ petition is an informal request that has no court procedure."),
("What is the difference between a Directive Principle and a Fundamental Right?",
 "Directive Principles in Part IV guide the State in governance and are not enforceable by courts in the same way as Fundamental Rights; Article 37 describes their status.",
 "Directive Principles are criminal offences, while Fundamental Rights are punishments."),
]

all_rows = [{"prompt": make_prompt(q), "question": q, "chosen": c, "rejected": r}
            for q, c, r in seed_pairs]
assert len(all_rows) == 30

with open(PREF_FILE, "w", encoding="utf-8") as f:
    for row in all_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("Wrote", len(all_rows), "preference pairs to", PREF_FILE)

# Hold out 6 pairs: used ONLY for testing, never for training the RM or GRPO
rng = random.Random(SEED)
idx = list(range(len(all_rows)))
rng.shuffle(idx)
held_out = [all_rows[i] for i in idx[:6]]
train_rows = [all_rows[i] for i in idx[6:]]
print(f"Train pairs: {len(train_rows)} | Held-out pairs: {len(held_out)}")
print("Held-out questions:", [r["question"] for r in held_out])

# -------------------- 2) TOKENIZER + HELPERS --------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
MAX_LEN = 512

def rm_score(model, text):
    """ONE text -> ONE score."""
    device = next(model.parameters()).device
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        return model(**enc).logits.float().squeeze().item()

def rm_pairwise_accuracy(model, rows):
    """How often score(chosen) > score(rejected). Label is always 'chosen wins',
    so precision/recall/F1 collapse to this number."""
    model.eval()
    wins, margins = 0, []
    for r in rows:
        s_c = rm_score(model, r["prompt"] + " " + r["chosen"])
        s_r = rm_score(model, r["prompt"] + " " + r["rejected"])
        wins += int(s_c > s_r)
        margins.append(s_c - s_r)
    return wins / len(rows), sum(margins) / len(margins)

# -------------------- 3) TRAIN REWARD MODEL (QLoRA) --------------------
rm_data = Dataset.from_list([
    {"chosen":   r["prompt"] + " " + r["chosen"],
     "rejected": r["prompt"] + " " + r["rejected"]}
    for r in train_rows
])
print(rm_data[0])

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=DTYPE,
    bnb_4bit_use_double_quant=True,
)

reward_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=1,
    quantization_config=bnb_config,
    torch_dtype=DTYPE,          # otherwise score head / norms load as bf16 and crash on T4
    device_map={"": 0},
    trust_remote_code=True,
)
if not USE_BF16:
    for _n, _p in reward_model.named_parameters():
        if _p.dtype == torch.bfloat16:
            _p.data = _p.data.to(torch.float16)
print("Reward model dtypes:", {str(p.dtype) for p in reward_model.parameters()})
reward_model.config.pad_token_id = tokenizer.pad_token_id

acc0, margin0 = rm_pairwise_accuracy(reward_model, held_out)
print(f"[RM before training] held-out pairwise accuracy = {acc0:.2f}, mean margin = {margin0:.3f}")

rm_lora = LoraConfig(
    task_type="SEQ_CLS",
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

reward_args = RewardConfig(
    output_dir=REWARD_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    num_train_epochs=5,
    learning_rate=1e-4,
    logging_steps=1,
    save_strategy="no",
    max_length=MAX_LEN,
    fp16=USE_FP16_AMP,
    bf16=USE_BF16,
    seed=SEED,
    report_to="none",
)

reward_trainer = RewardTrainer(
    model=reward_model,
    args=reward_args,
    processing_class=tokenizer,
    train_dataset=rm_data,
    peft_config=rm_lora,
)
force_dtypes(reward_trainer.model)     # trainable -> fp32, no bf16 left (fixes the unscale error)
reward_trainer.train()
reward_trainer.save_model(REWARD_DIR)
tokenizer.save_pretrained(REWARD_DIR)

rm = reward_trainer.model
rm.eval()
acc1, margin1 = rm_pairwise_accuracy(rm, held_out)
print(f"[RM after training ] held-out pairwise accuracy = {acc1:.2f}, mean margin = {margin1:.3f}")
print("Reward model saved:", REWARD_DIR)
if acc1 < 0.8:
    print("WARNING: reward model is weak on held-out pairs. GRPO would optimise a poor signal. "
          "Add more/harder pairs or train longer before trusting the GRPO result.")

# -------------------- 4) LOAD POLICY (Phase 2 adapter, trainable) --------------------
policy_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, torch_dtype=DTYPE, device_map={"": 0}, trust_remote_code=True
)
policy = PeftModel.from_pretrained(policy_base, PHASE2_ADAPTER, is_trainable=True)
force_dtypes(policy)
print("Policy dtypes:", {str(p.dtype) for p in policy.parameters()})
policy.print_trainable_parameters()

# -------------------- 5) REWARD FUNCTION + GRPO --------------------
def lawbot_reward(prompts, completions, **kwargs):
    scores = []
    for prompt, completion in zip(prompts, completions):
        if isinstance(completion, list):
            completion = " ".join(str(m.get("content", "")) for m in completion)
        elif isinstance(completion, dict):
            completion = str(completion.get("content", completion))
        if isinstance(prompt, list):
            prompt = " ".join(str(m.get("content", "")) for m in prompt)
        scores.append(float(rm_score(rm, prompt + " " + completion.strip())))
    return scores

_t = held_out[0]
print("Sanity check -> good:", lawbot_reward([_t["prompt"]], [_t["chosen"]]),
      "| bad:", lawbot_reward([_t["prompt"]], [_t["rejected"]]))

grpo_prompts = Dataset.from_list([{"prompt": r["prompt"]} for r in train_rows])

NUM_GEN = 4
BATCH = 4
ACCUM = 2
assert BATCH % NUM_GEN == 0 and (BATCH * ACCUM) % NUM_GEN == 0

grpo_args = GRPOConfig(
    output_dir=GRPO_DIR,
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,
    num_generations=NUM_GEN,
    max_completion_length=160,
    num_train_epochs=3,
    learning_rate=2e-5,
    logging_steps=1,
    save_strategy="no",
    fp16=USE_FP16_AMP,
    bf16=USE_BF16,
    seed=SEED,
    report_to="none",
)

grpo_trainer = GRPOTrainer(
    model=policy,
    reward_funcs=lawbot_reward,
    args=grpo_args,
    train_dataset=grpo_prompts,
    processing_class=tokenizer,
)
force_dtypes(grpo_trainer.model)       # trainable -> fp32, no bf16 left
grpo_trainer.train()
grpo_trainer.save_model(GRPO_DIR)
tokenizer.save_pretrained(GRPO_DIR)
print("GRPO adapter saved:", GRPO_DIR)

# -------------------- 6) FREE MEMORY --------------------
del grpo_trainer, policy, policy_base
gc.collect()
torch.cuda.empty_cache()

# -------------------- 7) BEFORE / AFTER ON HELD-OUT QUESTIONS --------------------
def load_policy(adapter_path):
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=DTYPE, device_map={"": 0}, trust_remote_code=True
    )
    m = PeftModel.from_pretrained(base, adapter_path)
    if not USE_BF16:
        for p in m.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.to(torch.float16)
    m.eval()
    return m

before_model = load_policy(PHASE2_ADAPTER)
after_model = load_policy(GRPO_DIR)

def generate_answer(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

results = []
for r in held_out:
    a_before = generate_answer(before_model, r["prompt"])
    a_after = generate_answer(after_model, r["prompt"])
    s_before = rm_score(rm, r["prompt"] + " " + a_before)
    s_after = rm_score(rm, r["prompt"] + " " + a_after)
    results.append({
        "question": r["question"],
        "reference_answer": r["chosen"],
        "before_answer": a_before,
        "after_answer": a_after,
        "rm_score_before": round(s_before, 3),
        "rm_score_after": round(s_after, 3),
        "human_accuracy_before": "", "human_accuracy_after": "",
        "human_clarity_before": "", "human_clarity_after": "",
        "human_citation_before": "", "human_citation_after": "",
    })
    print("\nQUESTION:", r["question"])
    print("REFERENCE:", r["chosen"])
    print(f"BEFORE (Phase 2/3 adapter) [RM {s_before:.2f}]:", a_before)
    print(f"AFTER  (GRPO adapter)      [RM {s_after:.2f}]:", a_after)

mean_before = sum(x["rm_score_before"] for x in results) / len(results)
mean_after = sum(x["rm_score_after"] for x in results) / len(results)
print(f"\nMean reward-model score on held-out questions: before = {mean_before:.3f}, after = {mean_after:.3f}")

with open(COMPARE_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader()
    w.writerows(results)
print("Saved comparison table for human scoring:", COMPARE_CSV)

print("\nNOTE: RM scores are only a proxy. Report the human accuracy / clarity / "
      "citation scores (fill the CSV) as the real before/after comparison.")