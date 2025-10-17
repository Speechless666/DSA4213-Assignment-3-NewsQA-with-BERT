
import os, json, random, argparse, numpy as np, torch
from datasets import load_dataset, Dataset, DatasetDict, load_from_disk
from transformers import (AutoTokenizer, AutoModelForQuestionAnswering,
                          TrainingArguments, Trainer, default_data_collator)
import evaluate

#CLI
ap = argparse.ArgumentParser()
ap.add_argument("--model_name", default="bert-base-uncased")
ap.add_argument("--method", choices=["full", "lora"], default="full")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--subset", type=int, default=0, help="0=full dataset, else N examples per split")
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--stride", type=int, default=128)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="runs/newsqa")
ap.add_argument("--cache_dir", default="data_cache/newsqa_flat")
ap.add_argument("--fp16", type=str, default="auto", help="auto|true|false")
ap.add_argument("--dump_errors", type=int, default=10, help="dump N hardest errors to CSV")
ap.add_argument("--errors_out", type=str, default="", help="errors.csv path (default: <out>/errors.csv)")
ap.add_argument("--resume", type=str, default="False", help="True/False or checkpoint path")
args = ap.parse_args()


random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

#Load/flatten NewsQA
def find_answer_start(ctx, ans):
    if not ans: return -1
    a = ans.strip()
    if not a: return -1
    i = ctx.find(a)
    if i != -1: return i
    return ctx.lower().find(a.lower())

def flatten_split(split_ds, split_name):
    ids, contexts, questions, answers = [], [], [], []
    kept = skipped = 0
    for row_idx, ex in enumerate(split_ds):
        ctx = ex["paragraph"]
        qs  = ex["questions"] or []
        an  = ex["answers"] or []
        n = min(len(qs), len(an))
        for i in range(n):
            q = (qs[i] or "").strip()
            a = (an[i] or "").strip()
            if not q or not a:
                skipped += 1; continue
            s = find_answer_start(ctx, a)
            if s == -1:
                skipped += 1; continue
            ids.append(f"{split_name}_{row_idx}_{i}")
            contexts.append(ctx); questions.append(q)
            answers.append({"text":[a], "answer_start":[s]}); kept += 1
    print(f"[{split_name}] kept={kept}, skipped={skipped}")
    return Dataset.from_dict({"id":ids, "context":contexts, "question":questions, "answers":answers})

if os.path.exists(args.cache_dir):
    print("[INFO] Loading cached dataset:", args.cache_dir)
    ds = load_from_disk(args.cache_dir)
else:
    raw = load_dataset("StellarMilk/newsqa")
    base = raw["train"]
    splits = base.train_test_split(test_size=0.10, seed=args.seed)
    flat_train = flatten_split(splits["train"], "train")
    flat_val   = flatten_split(splits["test"],  "validation")
    ds = DatasetDict({"train":flat_train, "validation":flat_val})
    os.makedirs(os.path.dirname(args.cache_dir), exist_ok=True)
    ds.save_to_disk(args.cache_dir)
    print("[INFO] Saved cache to", args.cache_dir)

if args.subset and args.subset > 0:
    ds = DatasetDict({
        "train": ds["train"].select(range(min(args.subset, len(ds["train"])))),
        "validation": ds["validation"].select(range(min(args.subset, len(ds["validation"])))),
    })
    print(f"[INFO] Using subset train={len(ds['train'])}, val={len(ds['validation'])}")

#Tokenization
tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
MAX_LEN, DOC_STRIDE = args.max_len, args.stride

def prep_train(examples):
    tokd = tok(
        [q.strip() for q in examples["question"]],
        examples["context"],
        truncation="only_second", max_length=MAX_LEN, stride=DOC_STRIDE,
        return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
    )
    sample_map = tokd.pop("overflow_to_sample_mapping")
    offsets = tokd["offset_mapping"]
    start_positions, end_positions = [], []
    for i, off in enumerate(offsets):
        input_ids_i = tokd["input_ids"][i]
        cls_index = input_ids_i.index(tok.cls_token_id) if tok.cls_token_id in input_ids_i else 0
        seq_ids = tokd.sequence_ids(i)
        ex_idx = sample_map[i]
        ans = examples["answers"][ex_idx]
        if len(ans["answer_start"]) == 0:
            start_positions.append(cls_index); end_positions.append(cls_index); continue
        s_char = ans["answer_start"][0]; e_char = s_char + len(ans["text"][0])
        t_start = 0
        while t_start < len(seq_ids) and seq_ids[t_start] != 1: t_start += 1
        t_end = len(seq_ids) - 1
        while t_end >= 0 and seq_ids[t_end] != 1: t_end -= 1
        if (t_start >= len(off) or t_end < 0 or off[t_start] is None or off[t_end] is None or
            not (off[t_start][0] <= s_char and off[t_end][1] >= e_char)):
            start_positions.append(cls_index); end_positions.append(cls_index)
        else:
            while t_start < len(off) and off[t_start] is not None and off[t_start][1] <= s_char: t_start += 1
            while t_end >= 0 and off[t_end]  is not None and off[t_end][0] >= e_char: t_end -= 1
            start_positions.append(max(0, t_start-1))
            end_positions.append(min(len(off)-1, t_end+1))
    tokd["start_positions"] = start_positions
    tokd["end_positions"] = end_positions
    tokd.pop("offset_mapping")
    return tokd

def prep_eval(examples):
    tokd = tok(
        [q.strip() for q in examples["question"]],
        examples["context"],
        truncation="only_second", max_length=MAX_LEN, stride=DOC_STRIDE,
        return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
    )
    sample_map = tokd.pop("overflow_to_sample_mapping")
    eids = []
    for i in range(len(tokd["input_ids"])):
        ex_idx = sample_map[i]
        eids.append(examples["id"][ex_idx])
        seq_ids = tokd.sequence_ids(i)
        off = tokd["offset_mapping"][i]
        tokd["offset_mapping"][i] = [o if seq_ids[k] == 1 else None for k,o in enumerate(off)]
    tokd["example_id"] = eids
    return tokd

enc_train = ds["train"].map(prep_train, batched=True, remove_columns=ds["train"].column_names)
enc_eval  = ds["validation"].map(prep_eval, batched=True, remove_columns=ds["validation"].column_names)

#Postprocess & Metrics
metric = evaluate.load("squad")
id2ctx  = {ex["id"]: ex["context"] for ex in ds["validation"]}
id2gold = {ex["id"]: ex["answers"] for ex in ds["validation"]}

def best_text_predictions_from_logits(start_logits, end_logits, enc_eval, id2ctx, max_answer_len=30):
    import numpy as np
    best = {}
    for i in range(len(enc_eval)):
        offsets = enc_eval[i]["offset_mapping"]
        eid = enc_eval[i]["example_id"]

        s_log = np.array(start_logits[i], dtype=np.float32)
        e_log = np.array(end_logits[i], dtype=np.float32)

        for k, off in enumerate(offsets):
            if off is None:
                s_log[k] = -1e9
                e_log[k] = -1e9

        K = 20
        top_s = np.argpartition(-s_log, K)[:K]
        top_e = np.argpartition(-e_log, K)[:K]
        best_score, best_span = -1e9, None
        for s in top_s:
            for e in top_e:
                if e < s or (e - s + 1) > max_answer_len:
                    continue
                score = float(s_log[s] + e_log[e])
                if score > best_score:
                    best_score, best_span = score, (s, e)

        if best_span is None:
            pred_text = ""
        else:
            s, e = best_span
            s_char, _ = offsets[s]; _, e_char = offsets[e]
            ctx = id2ctx.get(eid, "")
            pred_text = ctx[s_char:e_char] if 0 <= s_char <= e_char <= len(ctx) else ""

        best[eid] = (best_score, pred_text)
    return best


def compute_metrics(p):
    start_logits, end_logits = p.predictions
    best = best_text_predictions_from_logits(start_logits, end_logits, enc_eval, id2ctx)
    predictions = [{"id": k, "prediction_text": v[1]} for k, v in best.items()]
    references  = [{"id": k, "answers": id2gold[k]} for k in best if k in id2gold]
    return metric.compute(predictions=predictions, references=references)

#Model (full vs LoRA)
if args.method == "full":
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name, attn_implementation="eager")
else:
    from peft import LoraConfig, get_peft_model, TaskType
    base = AutoModelForQuestionAnswering.from_pretrained(args.model_name, attn_implementation="eager")
    peft_cfg = LoraConfig(task_type=TaskType.QUESTION_ANSWERING, r=8, lora_alpha=16, lora_dropout=0.1)
    model = get_peft_model(base, peft_cfg)

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"[PARAMS] total={total:,}  trainable={trainable:,}")

#Train/Eval
os.makedirs(args.out, exist_ok=True)

def _as_bool(s): 
    return str(s).lower() in {"1","true","yes","y","t"}

use_fp16 = (args.fp16.lower()=="true") or (args.fp16.lower()=="auto" and torch.cuda.is_available())

targs = TrainingArguments(
    output_dir=args.out,
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    learning_rate=args.lr if args.method=="full" else max(args.lr, 3e-4),
    num_train_epochs=args.epochs,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    save_safetensors=True,
    dataloader_num_workers=0,
    dataloader_pin_memory=False,
    logging_steps=10,
    fp16=use_fp16,
    report_to="none",
    seed=args.seed,
)

trainer = Trainer(
    model=model, args=targs,
    train_dataset=enc_train, eval_dataset=enc_eval,
    tokenizer=AutoTokenizer.from_pretrained(args.model_name, use_fast=True),
    data_collator=default_data_collator,
    compute_metrics=compute_metrics
)

resume_arg = None
if os.path.isdir(args.resume) or _as_bool(args.resume):
    resume_arg = args.resume if os.path.isdir(args.resume) else True

print(f"[{args.method.upper()}] Training...")
trainer.train(resume_from_checkpoint=resume_arg)
# --- Force metrics + errors ---
print("[EVAL] Forcing EM/F1 computation...")

timing = trainer.evaluate()

preds = trainer.predict(enc_eval)   
emf1  = compute_metrics(preds)     

metrics = {**timing, **emf1}
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("[METRICS]", metrics)

if args.dump_errors and args.dump_errors > 0:
    start_logits, end_logits = preds.predictions
    best = best_text_predictions_from_logits(start_logits, end_logits, enc_eval, id2ctx)
    id2q = {ex["id"]: ex["question"] for ex in ds["validation"]}
    rows = []
    for eid, (score, pred_text) in best.items():
        gold = id2gold.get(eid, {"text":[""]})["text"][0]
        q = id2q.get(eid, "")
        em = int(pred_text.strip().lower() == gold.strip().lower())
        rows.append({"id":eid,"em":em,"score":score,"question":q,"gold":gold,"pred":pred_text})
    rows.sort(key=lambda r: (r["em"], r["score"]))
    import pandas as pd
    out_csv = args.errors_out or os.path.join(args.out, "errors.csv")
    pd.DataFrame(rows[:args.dump_errors]).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[ERRORS] wrote {min(args.dump_errors, len(rows))} rows to {out_csv}")

trainer.save_model(args.out)
res = trainer.evaluate()
print("[RESULT]", res)

with open(os.path.join(args.out, "metrics.json"), "w") as f:
    json.dump(res, f, indent=2)

# Errors CSV
if args.dump_errors and args.dump_errors > 0:
    preds = trainer.predict(enc_eval)
    start_logits, end_logits = preds.predictions
    best = best_text_predictions_from_logits(start_logits, end_logits, enc_eval, id2ctx)
    id2q = {ex["id"]: ex["question"] for ex in ds["validation"]}
    rows = []
    for eid, (score, pred_text) in best.items():
        gold = id2gold.get(eid, {"text":[""]})["text"][0]
        q = id2q.get(eid, "")
        em = int(pred_text.strip().lower() == gold.strip().lower())
        rows.append({"id":eid, "em":em, "score":score, "question":q, "gold":gold, "pred":pred_text})
    rows.sort(key=lambda r: (r["em"], r["score"]))
    out_csv = args.errors_out if args.errors_out else os.path.join(args.out, "errors.csv")
    import pandas as pd
    pd.DataFrame(rows[:args.dump_errors]).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[INFO] wrote {min(args.dump_errors, len(rows))} errors to {out_csv}")
