#!/usr/bin/env python3
"""
ForgeLM — Trainer
#========UPADRASTA  HARSHA VARDHAN ========
LoRA fine-tuning for causal LMs (GPT-2, TinyLlama, Phi, etc.), CPU or GPU.

What's different from the original notebook baseline:
  - Prompt tokens are masked out of the loss (-100), so the model is only
    ever penalized for getting the RESPONSE wrong, not for "predicting" the
    instruction it was handed. This is the single biggest quality lever in
    the original script and was missing entirely.
  - Dynamic padding per-batch instead of padding every example to
    max_length. Same math, meaningfully less wasted compute.
  - A real train/val split with per-epoch evaluation, best-checkpoint
    selection, and early stopping — the baseline never looked at held-out
    data, so there was no way to tell overfitting from progress.
  - Every run writes runs/<run_name>/history.json + config.json. The
    ForgeLM UI's Training tab reads history.json directly to plot the loss
    curve — that's the "real data" behind the dashboard, no mock numbers.
  - One config controls everything (model, LoRA rank, data size, epochs...)
    instead of hand-editing two near-duplicate notebook cells.

Usage:
    python forgelm_train.py --run-name v3 --base-model gpt2 --epochs 3
    python forgelm_train.py --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --lora-r 16

Outputs:
    runs/<run_name>/adapter/       LoRA adapter + tokenizer (load this to serve)
    runs/<run_name>/history.json   step-by-step train/eval loss, for the UI
    runs/<run_name>/config.json    the exact config used for this run
"""

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

try:
    from transformers import BitsAndBytesConfig
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False

# Seed topics used to color the embedding atlas — chosen to match what an
# Alpaca-instruction-tuned model actually does, rather than copying category
# names (poetry / law / medicine / chinese...) from a general-purpose chat
# model's usage logs, which this model was never trained on.
ATLAS_ANCHORS = {
    "code":       "python function class variable loop import return def",
    "math":       "equation number calculate sum multiply divide algebra",
    "explain":    "explain describe define what is meaning concept because",
    "creative":   "write a poem story haiku imagine creative song",
    "list":       "list steps first second third finally instructions",
    "factual":    "history date location country capital fact year",
    "conversation": "hello thanks please could you would like",
}

PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# Known target-module sets for common small base models. Falls back to a
# GPT-2-shaped guess if the family isn't listed — override with --target-modules
# if that guess is wrong for your model.
TARGET_MODULES = {
    "gpt2": ["c_attn", "c_proj", "c_fc"],
    "tinyllama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
}

#========UPADRASTA  HARSHA VARDHAN ========
def guess_target_modules(model_name: str) -> list[str]:
    name = model_name.lower()
    for key, modules in TARGET_MODULES.items():
        if key in name:
            return modules
    return TARGET_MODULES["gpt2"]


@dataclass
class RunConfig:
    run_name: str = "v1"
    # gpt2 runs anywhere (CPU-safe). If a CUDA GPU is available, switch to
    # TinyLlama-1.1B-Chat-v1.0 for materially better generations — pass
    # --load-in-4bit on GPU so a 1.1B model still fits comfortably.
    base_model: str = "gpt2"
    dataset: str = "tatsu-lab/alpaca"
    train_samples: int = 2000
    val_samples: int = 200
    max_length: int = 256
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    epochs: int = 3
    batch_size: int = 1
    grad_accum: int = 4
    learning_rate: float = 1e-4
    warmup_steps: int = 50
    weight_decay: float = 0.01
    max_grad_norm: float = 0.3
    gradient_checkpointing: bool = False
    load_in_4bit: bool = False   # QLoRA — GPU only, needs bitsandbytes
    eval_every_steps: int = 50
    early_stopping_patience: int = 3
    num_threads: int = 4
    seed: int = 42

#========UPADRASTA  HARSHA VARDHAN ========
class HistoryLogger(TrainerCallback):
    """Streams every trainer.log() call straight to runs/<name>/history.json
    so the ForgeLM UI can poll it mid-training, not just after the run ends."""

    def __init__(self, path: Path, config: RunConfig):
        self.path = path
        self.config = config
        self.events = []
        self.start_time = time.time()
        self._flush()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        entry = {
            "step": state.global_step,
            "epoch": round(state.epoch or 0, 3),
            "elapsed_s": round(time.time() - self.start_time, 1),
            **{k: v for k, v in logs.items() if isinstance(v, (int, float))},
        }
        self.events.append(entry)
        self._flush()

    def _flush(self):
        self.path.write_text(json.dumps({
            "run_name": self.config.run_name,
            "base_model": self.config.base_model,
            "config": asdict(self.config),
            "status": "running",
            "events": self.events,
        }, indent=2))

    def finish(self, status="complete", trainable_params=None, total_params=None):
        data = json.loads(self.path.read_text())
        data["status"] = status
        data["trainable_params"] = trainable_params
        data["total_params"] = total_params
        data["total_time_s"] = round(time.time() - self.start_time, 1)
        self.path.write_text(json.dumps(data, indent=2))


def build_example_formatter(tokenizer, max_length: int):
    """Tokenizes prompt+response together but masks the prompt span with
    -100 so cross-entropy loss is only computed on the response tokens."""

    def _format(example):
        prompt = PROMPT_TEMPLATE.format(instruction=example["instruction"])
        if example.get("input"):
            prompt = prompt.replace(
                "### Response:\n",
                f"### Input:\n{example['input']}\n\n### Response:\n",
            )
        response = example["output"] + tokenizer.eos_token

        prompt_ids = tokenizer(prompt, truncation=True, max_length=max_length,
                                add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(prompt + response, truncation=True, max_length=max_length,
                              add_special_tokens=False)["input_ids"]

        labels = full_ids.copy()
        prompt_len = min(len(prompt_ids), len(full_ids))
        for i in range(prompt_len):
            labels[i] = -100

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

    return _format

#========UPADRASTA  HARSHA VARDHAN ========
class PadCollator:
    """Dynamic per-batch padding (left-pads labels with -100, not the pad token)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = self.tokenizer.pad_token_id

        input_ids, attn, labels = [], [], []
        for x in batch:
            n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * n)
            attn.append(x["attention_mask"] + [0] * n)
            labels.append(x["labels"] + [-100] * n)

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attn),
            "labels": torch.tensor(labels),
        }


def export_embedding_atlas(model, tokenizer, run_dir: Path, n_points: int = 1200):
    """PCA-projects a sample of the model's real token embeddings to 2D and
    labels each point by which Alpaca-task anchor it's closest to. This is
    the honest analog of the MoE "expert atlas": real vectors from the
    trained model, real projection, real nearest-neighbor coloring — not a
    stand-in for expert routing that doesn't exist in a dense model."""
    try:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        emb_layer = base.get_input_embeddings()
        emb = emb_layer.weight.detach().float().cpu().numpy()

        vocab_size = emb.shape[0]
        rng = np.random.default_rng(0)
        sample_ids = rng.choice(vocab_size, size=min(n_points, vocab_size), replace=False)

        anchor_names = list(ATLAS_ANCHORS.keys())
        anchor_vecs = []
        for phrase in ATLAS_ANCHORS.values():
            ids = tokenizer(phrase, add_special_tokens=False)["input_ids"]
            anchor_vecs.append(emb[ids].mean(axis=0))
        anchor_vecs = np.stack(anchor_vecs)

        sample_vecs = emb[sample_ids]
        centered = sample_vecs - sample_vecs.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj_2d = centered @ vt[:2].T

        anchor_centered = anchor_vecs - sample_vecs.mean(axis=0, keepdims=True)
        anchor_proj = anchor_centered @ vt[:2].T

        def cosine_sim(a, b):
            return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

        points = []
        for i, tid in enumerate(sample_ids):
            sims = [cosine_sim(sample_vecs[i], av) for av in anchor_vecs]
            best = int(np.argmax(sims))
            tok = tokenizer.decode([int(tid)]).strip() or "·"
            points.append({
                "x": float(proj_2d[i, 0]), "y": float(proj_2d[i, 1]),
                "token": tok[:16], "category": anchor_names[best],
            })

        anchors = [{"name": n, "x": float(anchor_proj[i, 0]), "y": float(anchor_proj[i, 1])}
                   for i, n in enumerate(anchor_names)]

        (run_dir / "atlas.json").write_text(json.dumps({
            "vocab_size": vocab_size, "sampled": len(points),
            "categories": anchor_names, "points": points, "anchors": anchors,
        }))
        print(f"Wrote embedding atlas ({len(points)} points) to {run_dir / 'atlas.json'}")
    except Exception as e:
        print(f"Skipped embedding atlas export: {e}")


def export_weight_deltas(model, run_dir: Path):
    """Mean absolute LoRA update per adapted layer — the real signal behind
    a 'which parts of the model actually changed' heatmap."""
    try:
        rows = []
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                for adapter_name in module.lora_A.keys():
                    A = module.lora_A[adapter_name].weight.detach().float()
                    B = module.lora_B[adapter_name].weight.detach().float()
                    delta = B @ A
                    rows.append({
                        "layer": name,
                        "mean_abs_delta": float(delta.abs().mean()),
                        "max_abs_delta": float(delta.abs().max()),
                    })
        (run_dir / "weight_deltas.json").write_text(json.dumps({"layers": rows}))
        print(f"Wrote LoRA weight-delta map ({len(rows)} layers) to {run_dir / 'weight_deltas.json'}")
    except Exception as e:
        print(f"Skipped weight-delta export: {e}")


def train(cfg: RunConfig):
    torch.manual_seed(cfg.seed)
    try:
        torch.set_num_threads(cfg.num_threads)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    run_dir = Path("runs") / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device == "cuda" else torch.float32
    quant_config = None
    if cfg.load_in_4bit:
        if device != "cuda":
            print("--load-in-4bit requires a CUDA GPU; ignoring on CPU.")
        elif not _HAS_BNB:
            print("bitsandbytes not installed; run `pip install bitsandbytes` for 4-bit. Ignoring.")
        else:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
        quantization_config=quant_config,
    )
    if device == "cpu":
        model = model.to("cpu")
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if quant_config is not None:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=guess_target_modules(cfg.base_model),
    )
    model = get_peft_model(model, peft_config)
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    raw = load_dataset(cfg.dataset, split=f"train[:{cfg.train_samples + cfg.val_samples}]")
    split = raw.train_test_split(test_size=cfg.val_samples, seed=cfg.seed)
    train_ds, eval_ds = split["train"], split["test"]

    formatter = build_example_formatter(tokenizer, cfg.max_length)
    train_ds = train_ds.map(formatter, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(formatter, remove_columns=eval_ds.column_names)

    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        optim="adamw_torch",
        eval_strategy="steps",
        eval_steps=cfg.eval_every_steps,
        save_strategy="steps",
        save_steps=cfg.eval_every_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fp16=(device == "cuda"),
        max_grad_norm=cfg.max_grad_norm,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="cosine",
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=cfg.seed,
    )

    history = HistoryLogger(run_dir / "history.json", cfg)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(tokenizer),
        callbacks=[
            history,
            EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience),
        ],
    )

    print(f"Starting training — run '{cfg.run_name}' on {len(train_ds)} examples, "
          f"{len(eval_ds)} held out for eval.")
    trainer.train()

    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    history.finish(trainable_params=trainable, total_params=total)
    print(f"Done. Adapter saved to {adapter_dir}")

    # Quick sanity-check generations, also appended to history for the UI.
    model.eval()
    samples = [
        "Write a haiku about artificial intelligence",
        "Explain what a Python dictionary is",
    ]
    generations = []
    for instruction in samples:
        prompt = PROMPT_TEMPLATE.format(instruction=instruction)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.2,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True).split("### Response:\n")[-1].strip()
        generations.append({"instruction": instruction, "response": text})
        print(f"\n{instruction}\n  -> {text}")

    data = json.loads((run_dir / "history.json").read_text())
    data["sample_generations"] = generations
    (run_dir / "history.json").write_text(json.dumps(data, indent=2))

    export_embedding_atlas(model, tokenizer, run_dir)
    export_weight_deltas(model, run_dir)

#========UPADRASTA  HARSHA VARDHAN ========
def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(description="ForgeLM LoRA trainer")
    defaults = RunConfig()
    for field, default in asdict(defaults).items():
        flag = "--" + field.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, action="store_true", default=default)
        else:
            p.add_argument(flag, type=type(default), default=default)
    ns = p.parse_args()
    return RunConfig(**vars(ns))


if __name__ == "__main__":
    train(parse_args())
