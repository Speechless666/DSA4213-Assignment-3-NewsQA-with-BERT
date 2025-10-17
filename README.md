**NewsQA fine-tuning: Full vs LoRA (reproducible baseline)**



Task: extractive QA on StellarMilk/newsqa (Hugging Face).

Two strategies: Full fine-tuning vs LoRA adapters.

We report EM/F1, wall-time, trainable params, and sample errors.



Requirements

Python 3.12



Packages:

pip install "transformers>=4.40" datasets evaluate peft accelerate pandas

pip install  evaluate



Optional GPU: (should be compatible with CPU only)

Any CUDA GPU supported by your PyTorch build.

RTX 50xx users: install PyTorch nightly cu128.



Quick start (CPU/GPU auto)

\# Full fine-tune (1 epoch)

python main.py --method full --epochs 1 --subset 0 --batch 8 --out runs/full\_e1 --dump\_errors 10



\# LoRA (1 epoch)

python main.py --method lora --epochs 1 --subset 0 --batch 8 --out runs/lora\_e1 --dump\_errors 10



Repro Fast (subset)

python main.py --method full --epochs 1 --subset 5000 --batch 8 --out runs/full\_subset

python main.py --method lora --epochs 1 --subset 5000 --batch 8 --out runs/lora\_subset



Outputs

Each --out folder contains:

config.json + weights (pytorch\_model.safetensors or LoRA adapters)

metrics.json (includes exact\_match and f1)

errors.csv (top-N hardest cases: question/gold/pred/score)

Training logs (HF Trainer)



Notes on Reproducibility

Dataset is auto-flattened and cached under data\_cache/newsqa\_flat to ensure identical splits.

Seeds fixed (--seed 42).

Mixed precision --fp16 auto (on GPU). Force CPU by --fp16 false.



Windows stability: we set dataloader\_num\_workers=0 and pin\_memory=False.



Typical results (1 epoch, full data; will vary)

Full FT: EM ≈ 33–38, F1 ≈ 47–55

LoRA: EM ≈ 31–36, F1 ≈ 45–52

Trainable params:

Full FT: ~110M (all)

LoRA r=8: ~1–2% trainable



Troubleshooting

Progress appears stuck on Windows → We already set num\_workers=0, pin\_memory=False. If it stalls, Ctrl+C and re-run with --resume True.

RTX 50xx won’t start → install PyTorch nightly cu128 and keep SDPA disabled (already handled).

No EM/F1 in metrics → ensure you’re on evaluate>=0.4.0; script uses evaluate.load("squad").

