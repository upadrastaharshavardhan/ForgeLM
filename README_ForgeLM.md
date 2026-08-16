# ForgeLM

A CPU-friendly LoRA fine-tuning setup, plus a local dashboard UI to chat with
the result and watch it train — styled after the "colibrì" screenshots you
shared, adapted honestly for what this model actually is.

## Why a rewrite of the training code

Your notebook's "improved" cell was already a real step up from the
baseline — bigger LoRA rank, more data, sampling with repetition penalty.
`forgelm_train.py` builds on that and fixes the two things that matter most
for output quality, which the notebook didn't do at all:

1. **Loss masking.** The notebook trains on the full `"### Instruction:
   ...### Response: ..."` string, so the model spends capacity learning to
   predict the *instruction* text too. `forgelm_train.py` masks the prompt
   span with `-100` so loss only comes from the response — this alone
   usually matters more than any hyperparameter tweak.
2. **A held-out eval set.** The notebook only ever watched training loss.
   Training loss going down tells you nothing about overfitting. The new
   script splits off a validation slice, evaluates periodically, keeps the
   best checkpoint, and stops early if eval loss stalls.

It also writes `runs/<name>/history.json` as it trains — that file is what
the dashboard's Training tab actually reads to draw the loss curve. No
placeholder numbers.

## Why the UI looks the way it does, and where it differs

The screenshots are a monitoring dashboard for a large **mixture-of-experts**
model — "Brain" and "Atlas" visualize which of 256 experts per layer got
routed to, and where each expert sits in topic space. GPT-2/TinyLlama + LoRA
is a **dense** model — there's no router and no population of experts, so a
literal copy of those two panels would just be decoration with invented
numbers.

`forgelm_ui.html` keeps the same dark telemetry identity (sidebar
connection/runtime panel, badge row, tab switcher, tok/s sparkline) but
grounds every panel in something that's actually true of this model:

- **Chat** — same shape as the reference, wired to a real OpenAI-compatible
  endpoint.
- **Training** — loss curve, run config, and sample generations from your
  actual run (`history.json`), plus a **LoRA weight-delta heatmap**: mean
  |change| per adapted layer, computed from the real saved adapter weights.
  This is the honest analog of the "Brain" panel — instead of expert
  routing heat, it's showing which layers the fine-tune actually moved.
- **Atlas** — a real PCA projection of the model's own token embeddings,
  colored by nearest match to seven Alpaca-task anchor phrases (code, math,
  explanation, creative writing, lists, factual recall, conversation) that
  reflect what this model was actually instruction-tuned on. Real vectors,
  real projection, real nearest-neighbor coloring — computed once after
  training and written to `atlas.json`.
- **Runtime** — CPU/RAM/VRAM, polled live, instead of an expert-routing
  heatmap that wouldn't exist.

## Picking a base model — CPU vs GPU

`gpt2` is the safe default: trains and runs anywhere, no GPU required, but
its generations are noticeably weaker. If you have any CUDA GPU available
(even a free Colab T4), switch to TinyLlama — same LoRA pipeline, much
better output quality, and 4-bit loading keeps it small enough to fine-tune
comfortably:

```bash
pip install transformers datasets peft accelerate fastapi uvicorn psutil bitsandbytes

# CPU-safe baseline
python forgelm_train.py --run-name v1 --base-model gpt2 --epochs 3

# Best quality, GPU required (4-bit QLoRA keeps VRAM low)
python forgelm_train.py --run-name v1 --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --load-in-4bit --lora-r 16 --epochs 3 --train-samples 4000

# Serve either one — pass --load-in-4bit here too if you trained that way
python forgelm_serve.py --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --adapter runs/v1/adapter --load-in-4bit --model-name ForgeLM-v1 --port 8000
```
```
# FOR LESS TRAINING TIME 

python forgelm_train.py --run-name v1-quick --base-model gpt2 --epochs 1 --train-samples 500 --val-samples 50 --eval-every-steps 100

```

Then open `forgelm_ui.html` in a browser (just double-click it, no build
step) and it auto-probes `http://127.0.0.1:8000/v1`. Change the endpoint in
the sidebar if you're serving elsewhere.

## Files

| File | What it is |
|---|---|
| `forgelm_train.py` | LoRA/QLoRA training script — masked loss, eval/early stopping, JSON run logging, embedding-atlas + weight-delta export |
| `forgelm_serve.py` | FastAPI server — `/v1/chat/completions`, `/v1/system`, `/v1/training/history`, `/v1/training/atlas`, `/v1/training/weights` |
| `forgelm_ui.html` | The dashboard — single file, no build step |

Each run under `runs/<name>/` after training contains: `adapter/` (the
LoRA weights + tokenizer), `history.json` (loss curve + sample
generations), `atlas.json` (embedding projection), and `weight_deltas.json`
(per-layer change magnitudes).
