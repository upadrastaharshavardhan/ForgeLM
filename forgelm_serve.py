#!/usr/bin/env python3
"""
ForgeLM — Serve
#========UPADRASTA  HARSHA VARDHAN ========
Loads a base model + LoRA adapter (from forgelm_train.py) and exposes:

  POST /v1/chat/completions   OpenAI-compatible — what the ForgeLM UI's Chat tab calls
  POST /v1/completions        Same, raw-prompt form
  GET  /v1/system             Live CPU / RAM / (GPU if present) usage — Runtime tab
  GET  /v1/training/history   The run's history.json — Training tab's loss chart
  GET  /v1/models             Minimal model list, for the UI's "probe server" check

Run:
    pip install fastapi uvicorn psutil
    python forgelm_serve.py --adapter runs/v1/adapter --port 8000

Then point the ForgeLM UI's API endpoint field at http://127.0.0.1:8000/v1
"""

import argparse
import json
import time
from pathlib import Path

import psutil
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

app = FastAPI(title="ForgeLM Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = {"model": None, "tokenizer": None, "device": "cpu", "model_name": "forgelm",
         "run_dir": None, "load_time_s": None}

PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def load_model(base_model: str, adapter_path: str | None, model_name: str, load_in_4bit: bool = False):
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if load_in_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        quantization_config=quant_config,
    )
    if quant_config is None:
        base = base.to(device)

    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
    model.eval()

    STATE.update(model=model, tokenizer=tokenizer, device=device,
                  model_name=model_name, load_time_s=round(time.time() - t0, 1))
    print(f"Loaded {model_name} on {device} in {STATE['load_time_s']}s")


def generate(instruction: str, max_tokens=150, temperature=0.8, top_p=0.9,
             repetition_penalty=1.2):
    tokenizer, model, device = STATE["tokenizer"], STATE["model"], STATE["device"]
    prompt = PROMPT_TEMPLATE.format(instruction=instruction)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - t0
    text = tokenizer.decode(out[0], skip_special_tokens=True).split("### Response:\n")[-1].strip()
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    return text, elapsed, n_new


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = 150
    temperature: float = 0.8
    top_p: float = 0.9


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int = 150
    temperature: float = 0.8
    top_p: float = 0.9


@app.get("/v1/models")
def models():
    return {"data": [{"id": STATE["model_name"], "object": "model"}]}


@app.get("/v1/system")
def system():
    vm = psutil.virtual_memory()
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "vram_used_mb": round(torch.cuda.memory_allocated(0) / 1e6),
            "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1e6),
        }
    return {
        "device": STATE["device"],
        "model_name": STATE["model_name"],
        "load_time_s": STATE["load_time_s"],
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_used_gb": round((vm.total - vm.available) / 1e9, 2),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "gpu": gpu,
    }


@app.get("/v1/training/history")
def training_history(run: str = "v1"):
    path = Path("runs") / run / "history.json"
    if not path.exists():
        return {"error": f"no history for run '{run}'", "events": []}
    return json.loads(path.read_text())


@app.get("/v1/training/atlas")
def training_atlas(run: str = "v1"):
    path = Path("runs") / run / "atlas.json"
    if not path.exists():
        return {"error": f"no atlas for run '{run}'", "points": []}
    return json.loads(path.read_text())


@app.get("/v1/training/weights")
def training_weights(run: str = "v1"):
    path = Path("runs") / run / "weight_deltas.json"
    if not path.exists():
        return {"error": f"no weight-delta map for run '{run}'", "layers": []}
    return json.loads(path.read_text())


@app.post("/v1/completions")
def completions(req: CompletionRequest):
    text, elapsed, n_new = generate(req.prompt, req.max_tokens, req.temperature, req.top_p)
    return {
        "id": "cmpl-forgelm",
        "object": "text_completion",
        "model": STATE["model_name"],
        "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
        "forgelm_stats": {"latency_s": round(elapsed, 2),
                           "tokens_per_s": round(n_new / elapsed, 2) if elapsed > 0 else 0},
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    # This model was instruction-tuned on single-turn Alpaca-style prompts, so
    # collapse history into one instruction rather than pretending it's a real
    # multi-turn chat model.
    instruction = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
    text, elapsed, n_new = generate(instruction, req.max_tokens, req.temperature, req.top_p)
    return {
        "id": "chatcmpl-forgelm",
        "object": "chat.completion",
        "model": STATE["model_name"],
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "forgelm_stats": {"latency_s": round(elapsed, 2),
                           "tokens_per_s": round(n_new / elapsed, 2) if elapsed > 0 else 0},
    }

#========UPADRASTA  HARSHA VARDHAN ========
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="gpt2")
    p.add_argument("--adapter", default=None, help="path to a saved LoRA adapter, e.g. runs/v1/adapter")
    p.add_argument("--model-name", default="ForgeLM-v1")
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA-style 4-bit load, GPU only")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    load_model(args.base_model, args.adapter, args.model_name, args.load_in_4bit)
    uvicorn.run(app, host=args.host, port=args.port)
