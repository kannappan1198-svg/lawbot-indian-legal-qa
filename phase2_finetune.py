"""
LawBot - Phase 2: QLoRA fine-tuning + evaluation (+ optional Groq judge)
QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the Phase 1 data + Groq LLM-as-judge.
Needs: GPU runtime (T4), /content/lawbot_out/{train,val}.jsonl from Phase 1,
       optional Colab Secret GROQ_API_KEY (key icon in the left sidebar, Notebook access ON).
If imports fail right after the first install: restart the runtime/session, then run again.
"""

# ======================================================================
# 0. Install (skipped if already installed)
# ======================================================================
import subprocess, sys
try:
    import unsloth  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "evaluate", "rouge_score", "bert-score", "groq"], check=True)

# ======================================================================
# 1. Groq API key (Colab Secrets -> env var -> hidden prompt; press Enter to skip the judge)
# ======================================================================
import os, getpass

def load_groq_key():
    key = None
    try:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")                  # Colab Secrets
    except Exception:
        pass
    key = key or os.environ.get("GROQ_API_KEY") or getpass.getpass("Paste GROQ_API_KEY (hidden, Enter to skip Groq judge): ")
    return (key or "").strip()

GROQ_KEY = load_groq_key()
mask   = lambda k: k[:4] + "*" * 8 + k[-4:]
redact = lambda s: str(s).replace(GROQ_KEY, mask(GROQ_KEY)) if GROQ_KEY else str(s)
if GROQ_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_KEY                   # the groq client reads it from here
    print("Groq key loaded:", mask(GROQ_KEY))
else:
    print("No Groq key -> the judge step will be skipped")

# ======================================================================
# 2. Config and data
# ======================================================================
from unsloth import FastLanguageModel, is_bf16_supported   # import unsloth first
import json, re, os, random, shutil
import numpy as np, pandas as pd, torch
from datasets import Dataset

DATA_DIR    = "/content/lawbot_out"       # folder from Phase 1 (train.jsonl, val.jsonl)
ADAPTER_DIR = "/content/lawbot_adapter"
MODEL_NAME  = "unsloth/Qwen2.5-1.5B-Instruct"
MAX_SEQ     = 1024
N_EVAL      = 200                         # validation questions used for evaluation
SEED        = 42
SYSTEM = ("You are LawBot, an assistant for Indian law (IPC, CrPC and the Constitution). "
          "Answer accurately and cite the relevant Section or Article. For educational use only.")

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]

train_rows = read_jsonl(f"{DATA_DIR}/train.jsonl")
val_rows   = read_jsonl(f"{DATA_DIR}/val.jsonl")
print("train:", len(train_rows), "| val:", len(val_rows))
print(train_rows[0])

# ======================================================================
# 3. Load 4-bit model + LoRA adapters
# ======================================================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME, max_seq_length=MAX_SEQ, load_in_4bit=True, dtype=None)

model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED)
model.print_trainable_parameters()

# ======================================================================
# 4. Format data with the chat template
# ======================================================================
def to_text(r):
    msgs = [{"role": "system",    "content": SYSTEM},
            {"role": "user",      "content": r["instruction"]},
            {"role": "assistant", "content": r["output"]}]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

cols = list(train_rows[0].keys())
train_ds = Dataset.from_list(train_rows).map(to_text, remove_columns=cols)
val_ds   = Dataset.from_list(random.Random(SEED).sample(val_rows, min(200, len(val_rows)))).map(to_text, remove_columns=cols)
print(train_ds[0]["text"][:600])

# ======================================================================
# 5. Evaluation helpers (ROUGE-L, BERTScore F1, Section hit rate)
# ======================================================================
import evaluate
from bert_score import score as bertscore
rouge = evaluate.load("rouge")

REF_RE = re.compile(r"\b(?:Sections?|Sec\.?|Articles?|Art\.?)\s*\d+[A-Za-z]*(?:\s*(?:[-–]|to|and|,)\s*\d+[A-Za-z]*)*", re.I)
def sec_nums(text_or_list):
    items = text_or_list if isinstance(text_or_list, list) else [m.group(0) for m in REF_RE.finditer(text_or_list)]
    return set(re.findall(r"\d+[A-Za-z]?", " ".join(items)))

@torch.no_grad()
def generate(rows, bs=16, max_new=200):
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    outs = []
    for i in range(0, len(rows), bs):
        prompts = [tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["instruction"]}],
            tokenize=False, add_generation_prompt=True) for r in rows[i:i+bs]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=MAX_SEQ - max_new).to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             use_cache=True, pad_token_id=tokenizer.pad_token_id)
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]

def evaluate_model(tag, rows):
    preds = generate(rows)
    refs  = [r["output"] for r in rows]
    rl = rouge.compute(predictions=preds, references=refs)["rougeL"]
    _, _, f1 = bertscore(preds, refs, lang="en", batch_size=16)
    cited = [(p, r) for p, r in zip(preds, rows) if r["sections"]]
    hit = np.mean([bool(sec_nums(p) & sec_nums(r["sections"])) for p, r in cited]) if cited else float("nan")
    return {"model": tag, "ROUGE-L": round(rl, 4), "BERTScore-F1": round(f1.mean().item(), 4),
            "Section-hit-rate": round(float(hit), 4), "avg_words": round(np.mean([len(p.split()) for p in preds]), 1)}, preds

eval_rows = random.Random(SEED).sample(val_rows, min(N_EVAL, len(val_rows)))
print("eval questions:", len(eval_rows))

# ======================================================================
# 6. Baseline (LoRA still zero-initialised = untuned base model)
# ======================================================================
base_res, base_preds = evaluate_model("Base Qwen2.5-1.5B", eval_rows)
print(base_res)

# ======================================================================
# 7. Train
# ======================================================================
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

FastLanguageModel.for_training(model)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=val_ds,
    args=SFTConfig(
        dataset_text_field="text", max_seq_length=MAX_SEQ,   # if TRL complains, rename to max_length
        per_device_train_batch_size=4, gradient_accumulation_steps=4,   # effective batch = 16
        num_train_epochs=1, learning_rate=2e-4, warmup_ratio=0.05, lr_scheduler_type="linear",
        weight_decay=0.01, optim="adamw_8bit", seed=SEED,
        fp16=not is_bf16_supported(), bf16=is_bf16_supported(),
        logging_steps=10, eval_strategy="epoch", save_strategy="no",
        report_to="none", output_dir="outputs"))

# Compute loss only on the assistant answer, not on the question
trainer = train_on_responses_only(trainer,
    instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
stats = trainer.train()
print(f"Training time: {stats.metrics['train_runtime']/60:.1f} min | final train loss: {stats.metrics['train_loss']:.4f}")

import matplotlib.pyplot as plt
log = trainer.state.log_history
tr = [(l["step"], l["loss"]) for l in log if "loss" in l]
ev = [(l["step"], l["eval_loss"]) for l in log if "eval_loss" in l]
plt.figure(figsize=(7, 4))
plt.plot(*zip(*tr), label="train loss")
if ev: plt.plot(*zip(*ev), "o-", label="val loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("LawBot QLoRA training")
plt.savefig("loss_curve.png", dpi=150, bbox_inches="tight"); plt.show()

# ======================================================================
# 7b. Save the adapter right after training (safe if later steps fail)
# ======================================================================
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print("Adapter saved to", ADAPTER_DIR)

# ======================================================================
# 8. Evaluate the tuned model and compare
# ======================================================================
tuned_res, tuned_preds = evaluate_model("LawBot (QLoRA tuned)", eval_rows)
results = pd.DataFrame([base_res, tuned_res]).set_index("model")
print(results)
results.to_csv("eval_results.csv")
json.dump({"base": base_res, "tuned": tuned_res}, open("eval_results.json", "w"), indent=2)

# Side-by-side examples (useful screenshots for the report)
for i in range(3):
    print("Q      :", eval_rows[i]["instruction"])
    print("REF    :", eval_rows[i]["output"][:300])
    print("BASE   :", base_preds[i][:300])
    print("TUNED  :", tuned_preds[i][:300])
    print("-" * 80)

# ======================================================================
# 9. Groq LLM-as-judge (blind A/B, skipped if no key)
# ======================================================================
if GROQ_KEY:
    from groq import Groq
    import time

    client = Groq()                                   # no api_key argument: it is read from the environment
    JUDGE_MODEL = os.environ.get("GROQ_JUDGE_MODEL", "llama-3.3-70b-versatile")   # model-not-found (404)? set GROQ_JUDGE_MODEL to one printed in the list above

    try:
        print([m.id for m in client.models.list().data])   # connection test + currently available models
    except Exception as e:
        print("Groq connection problem:", redact(e))

    def map_result(out, swap):
        """Judge saw (A, B). If swap is True: A = tuned, B = base. Returns (base_scores, tuned_scores, winner)."""
        tuned_letter = "A" if swap else "B"
        base_letter  = "B" if swap else "A"
        w = out.get("winner", "tie")
        winner = "tie" if w == "tie" else ("tuned" if w == tuned_letter else "base")
        return out[base_letter], out[tuned_letter], winner

    JUDGE_SYS = ("You are a strict examiner of Indian law (IPC, CrPC, Constitution). "
                 "Compare two answers against the reference answer. Penalise invented law and wrong Section/Article numbers.")

    def judge_prompt(q, ref, a, b, cut=700):
        return (f"Question: {q}\n\nReference answer (ground truth): {ref[:cut]}\n\n"
                f"Answer A: {a[:cut]}\n\nAnswer B: {b[:cut]}\n\n"
                "Score each answer from 1 to 5 on:\n"
                "- accuracy: facts agree with the reference, nothing invented\n"
                "- citation: the correct Section/Article is cited (1 if none or wrong)\n"
                "- clarity: clear and well structured\n"
                'Return ONLY JSON like {"A": {"accuracy": 3, "citation": 2, "clarity": 4}, '
                '"B": {"accuracy": 3, "citation": 2, "clarity": 4}, "winner": "A" or "B" or "tie"}')

    def groq_json(messages, retries=5):
        for i in range(retries):
            try:
                r = client.chat.completions.create(model=JUDGE_MODEL, messages=messages, temperature=0,
                                                   max_tokens=300, response_format={"type": "json_object"})
                return json.loads(r.choices[0].message.content)
            except Exception as e:
                msg = redact(e).lower()
                time.sleep(8 * (i + 1) if ("429" in msg or "rate" in msg) else 2)   # back off on rate limits
        return None

    N_JUDGE   = min(50, len(eval_rows))    # lower this if you hit rate limits
    REQ_SLEEP = 3                           # seconds between calls (free tier has per-minute limits)

    rng, recs = random.Random(SEED), []
    for i in range(N_JUDGE):
        swap = rng.random() < 0.5           # randomise A/B order so position bias cannot favour either model
        a, b = (tuned_preds[i], base_preds[i]) if swap else (base_preds[i], tuned_preds[i])
        out = groq_json([{"role": "system", "content": JUDGE_SYS},
                         {"role": "user", "content": judge_prompt(eval_rows[i]["instruction"], eval_rows[i]["output"], a, b)}])
        if out:
            try:
                bs, ts, winner = map_result(out, swap)
                recs.append({"q": eval_rows[i]["instruction"], "winner": winner,
                             **{f"base_{k}": bs[k] for k in ("accuracy", "citation", "clarity")},
                             **{f"tuned_{k}": ts[k] for k in ("accuracy", "citation", "clarity")}})
            except (KeyError, TypeError):
                pass                        # malformed judge output, skip this row
        time.sleep(REQ_SLEEP)
    print(f"judged {len(recs)} / {N_JUDGE} questions")

    if recs:
        jd = pd.DataFrame(recs)
        jd.to_csv("judge_results.csv", index=False)
        summary = pd.DataFrame({
            "Base":  [jd[f"base_{k}"].mean()  for k in ("accuracy", "citation", "clarity")],
            "Tuned": [jd[f"tuned_{k}"].mean() for k in ("accuracy", "citation", "clarity")]},
            index=["accuracy (1-5)", "citation (1-5)", "clarity (1-5)"]).round(2)
        print(summary)
        print("Win rate:", (jd["winner"].value_counts(normalize=True) * 100).round(1).to_dict(), "(%)")
    else:
        print("No judge results (every Groq call failed) - skipping the judge summary.")

# ======================================================================
# 10. Package results + adapter
# ======================================================================
for f in ["eval_results.csv", "eval_results.json", "loss_curve.png", "judge_results.csv"]:
    if os.path.exists(f):
        shutil.copy(f, ADAPTER_DIR)
shutil.make_archive("/content/lawbot_adapter", "zip", ADAPTER_DIR)
print("Saved: /content/lawbot_adapter.zip")

# Optional: back up to Google Drive / download (Colab wipes /content when the runtime resets)
SAVE_TO_DRIVE = False
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    shutil.copy("/content/lawbot_adapter.zip", "/content/drive/MyDrive/lawbot_adapter.zip")
