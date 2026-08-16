# 🔥 ForgeLM

<img width="1983" height="793" alt="image" src="https://github.com/user-attachments/assets/2b7fb7ef-7a73-4638-8e24-f7724d61dd01" />


### **A Local AI Fine-Tuning & Model Intelligence Workbench**

> **Fine-tune. Serve. Chat. Observe. Understand.**
>
> ForgeLM turns local language-model fine-tuning into a complete, inspectable workflow — from training a small causal language model with **LoRA/QLoRA**, to serving the resulting adapter through an **OpenAI-compatible local API**, to interacting with the model through a zero-build browser dashboard and inspecting what the training process actually changed.

<p align="center">

**🏠 100% Local** • **🧠 LoRA / QLoRA** • **⚡ CPU / GPU** • **💬 OpenAI-Compatible API** • **📈 Live Training Analytics** • **🗺️ Embedding Atlas** • **🖥️ Runtime Monitoring**

</p>

<p align="center">

### Developed by **Harshavardhan Upadrasta**

</p>




> 📁 **Runs Folder:** Due to the file size limitations of GitHub, the complete execution/runs folder has been added separately. Please download the folder from the link below and add it to your project repository if you want to reproduce the included runs and results.
>
> <p align="center">
>   <a href="https://drive.google.com/file/d/1IRRKj5sqIH8IA3rXpDJEf8qgeXUs947L/view?usp=sharing">
>     📂 <strong>Download Runs Folder</strong>
>   </a>
> </p>


## 🔄 GitHub Pages Entry File

**`forgelm_ui.html` → `index.html`**

> For GitHub Pages compatibility, the main UI file has been renamed from **`forgelm_ui.html`** to **`index.html`**. GitHub Pages automatically serves `index.html` as the default entry page.
> 
---

## 🌌 What Is ForgeLM?

ForgeLM is a **local-first language-model experimentation platform** designed to make small-model fine-tuning understandable, observable, and immediately usable.

Instead of stopping after:

```text
Dataset → Training → Loss printed in terminal → Done
```

ForgeLM creates a complete lifecycle:

```text
                    ┌──────────────────────────┐
                    │      TRAINING DATA       │
                    │   Instructions / Tasks   │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │     FORGELM TRAINER      │
                    │                          │
                    │   LoRA / QLoRA           │
                    │   Causal Language Model  │
                    │   CPU / GPU              │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │       TRAINED RUN        │
                    │                          │
                    │   Adapter                │
                    │   Checkpoints            │
                    │   Configuration          │
                    │   Loss History           │
                    │   Atlas Projection       │
                    │   Weight Deltas          │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
        ┌─────────────────────┐   ┌─────────────────────┐
        │   LOCAL API SERVER  │   │   TRAINING ARTIFACTS │
        │                     │   │                     │
        │ FastAPI             │   │ Loss curves         │
        │ OpenAI-compatible   │   │ LoRA changes        │
        │ localhost           │   │ Embeddings          │
        └──────────┬──────────┘   └──────────┬──────────┘
                   │                         │
                   └────────────┬────────────┘
                                ▼
                    ┌──────────────────────────┐
                    │      FORGELM DASHBOARD   │
                    │                          │
                    │  💬 Chat                 │
                    │  📈 Training             │
                    │  🗺️ Atlas                │
                    │  ⚙️ Runtime              │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │     HUMAN UNDERSTANDING  │
                    │                          │
                    │ What did the model learn?│
                    │ How did training behave? │
                    │ What changed?            │
                    │ How fast is inference?   │
                    └──────────────────────────┘
```

---

# 🚀 Why ForgeLM?

Most small-model fine-tuning workflows focus almost entirely on the training loop.

ForgeLM focuses on the **complete lifecycle**.

### Traditional workflow

```text
Dataset
   ↓
Training Script
   ↓
Console Logs
   ↓
Model File
```

### ForgeLM workflow

```text
Dataset
   ↓
Fine-Tuning
   ↓
Evaluation
   ↓
Run Artifacts
   ↓
Adapter
   ↓
Local API
   ↓
Interactive Chat
   ↓
Training Analytics
   ↓
Embedding Visualization
   ↓
Weight-Delta Inspection
   ↓
Runtime Monitoring
```

The result is not simply a trained adapter.

It is a **complete local model experimentation environment**.

---

# ✨ Core Capabilities

| Capability | ForgeLM |
|---|---|
| Local fine-tuning | ✅ |
| LoRA | ✅ |
| QLoRA-style 4-bit loading | ✅ |
| CPU training | ✅ |
| GPU training | ✅ |
| GPT-2 support | ✅ |
| TinyLlama support | ✅ |
| Custom causal LM support | ✅ |
| Train/eval loss tracking | ✅ |
| Held-out evaluation | ✅ |
| Early stopping | ✅ |
| Checkpoint generation | ✅ |
| Local model serving | ✅ |
| OpenAI-compatible API | ✅ |
| Browser-based dashboard | ✅ |
| Live chat | ✅ |
| Live token/sec | ✅ |
| Latency visibility | ✅ |
| Training visualization | ✅ |
| LoRA weight-delta visualization | ✅ |
| Embedding Atlas | ✅ |
| CPU monitoring | ✅ |
| RAM monitoring | ✅ |
| VRAM monitoring | ✅ |
| Request monitoring | ✅ |
| No frontend build step | ✅ |
| No cloud account required | ✅ |

---

# 🧠 Architecture

ForgeLM is intentionally composed of three lightweight components.

```text
                         ┌─────────────────────────┐
                         │       ForgeLM UI        │
                         │    forgelm_ui.html      │
                         │                         │
                         │  Chat                  │
                         │  Training              │
                         │  Atlas                 │
                         │  Runtime               │
                         └────────────┬────────────┘
                                      │
                               HTTP / localhost
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │    ForgeLM Server       │
                         │   forgelm_serve.py      │
                         │                         │
                         │ FastAPI                 │
                         │ OpenAI-compatible API   │
                         │ Model inference         │
                         │ Runtime telemetry       │
                         └────────────┬────────────┘
                                      │
                         Loads base model + adapter
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │    Trained Artifacts    │
                         │                         │
                         │ Adapter                 │
                         │ Tokenizer               │
                         │ Config                  │
                         │ History                 │
                         │ Atlas                   │
                         │ Weight deltas           │
                         └─────────────────────────┘

                                      ▲
                                      │
                                      │ generated by
                                      │
                         ┌────────────┴────────────┐
                         │     ForgeLM Trainer     │
                         │    forgelm_train.py     │
                         │                         │
                         │ Dataset                 │
                         │ LoRA / QLoRA            │
                         │ Evaluation              │
                         │ Checkpoints             │
                         │ Training history        │
                         └─────────────────────────┘
```

---

# 🏗️ Project Components

## 1. `forgelm_train.py`

The training engine responsible for fine-tuning supported causal language models.

It handles:

- Base-model loading
- Dataset loading
- Training/validation split
- LoRA configuration
- QLoRA-style 4-bit loading
- Training
- Evaluation
- Checkpoints
- Training history
- Early stopping
- Adapter persistence
- Embedding projection artifacts
- LoRA weight-delta artifacts

<img width="1211" height="675" alt="train3" src="https://github.com/user-attachments/assets/23d2a1dc-02f5-4052-be39-e1cd81cbc3f3" />

<img width="1393" height="648" alt="train4" src="https://github.com/user-attachments/assets/d21e7247-6cb1-4da3-9bd7-f574bdf1c835" />

<img width="1235" height="668" alt="train5" src="https://github.com/user-attachments/assets/c2241b77-bb9b-447a-8a58-cf34038eba90" />

<img width="1231" height="665" alt="train8" src="https://github.com/user-attachments/assets/d6a00933-0da1-4a09-a5b4-7fa2df35e9eb" />

<img width="1211" height="675" alt="train3" src="https://github.com/user-attachments/assets/6a52eca5-6862-489c-a786-cca16f4a577f" />

---

## 2. `forgelm_serve.py`

The inference layer that converts the trained model into a local API.

Powered by:

- FastAPI
- Uvicorn
- Transformers
- PEFT

It provides an **OpenAI-compatible API surface**, allowing applications to communicate with the locally hosted model using familiar API patterns.

<img width="1396" height="650" alt="train2" src="https://github.com/user-attachments/assets/b0a744b3-9423-4cb9-8918-60fcf550afc5" />

<img width="1866" height="1075" alt="train1" src="https://github.com/user-attachments/assets/a9533703-be4d-4338-99d0-082e2d17024d" />

<img width="1231" height="665" alt="train8" src="https://github.com/user-attachments/assets/8823fbd2-e1b2-4e5e-ab83-31671c58ed79" />

<img width="1217" height="393" alt="ui" src="https://github.com/user-attachments/assets/9455d5f2-a398-4b3b-8982-711698a8098c" />

<img width="1225" height="663" alt="ui log" src="https://github.com/user-attachments/assets/4a45b482-4dde-424d-99bb-da75e80754f1" />

---

## 3. `forgelm_ui.html`

A completely self-contained browser dashboard.

There is:

- No React build
- No npm installation
- No frontend compilation
- No separate frontend server

Simply open the HTML file.

The dashboard communicates with the local API over `localhost`.

<img width="201" height="195" alt="image" src="https://github.com/user-attachments/assets/ea6d18a2-8575-4998-a2a2-dbebdcae6e8f" />


---

# 🖥️ Dashboard

ForgeLM provides four primary views.

## 💬 1. Chat

Interact directly with your locally served model.

The Chat interface provides:

- Prompt input
- Model responses
- Token generation speed
- Request latency
- Local inference experience

```text
┌──────────────────────────────────────────────┐
│ ForgeLM                                      │
├──────────────────────────────────────────────┤
│                                              │
│  You                                        │
│  Explain how LoRA works.                    │
│                                              │
│  ForgeLM                                    │
│  LoRA fine-tunes a model by learning...     │
│                                              │
├──────────────────────────────────────────────┤
│ Prompt: ____________________________ [Send]  │
│                                              │
│             42 tok/s    1.8s latency        │
└──────────────────────────────────────────────┘
```

<img width="1914" height="899" alt="ui4" src="https://github.com/user-attachments/assets/dd99d7ab-2a06-4364-b692-0660b4dce933" />

<img width="1914" height="895" alt="ui5" src="https://github.com/user-attachments/assets/e910c573-0321-4107-9a9e-45596bdded52" />

<img width="1920" height="852" alt="ui7" src="https://github.com/user-attachments/assets/062d55d7-286e-4921-b7f3-b5ea24d6d367" />

---

# 📈 2. Training

The Training tab exposes what happened during fine-tuning.

It includes:

- Training loss
- Evaluation loss
- Training configuration
- Hyperparameters
- LoRA changes
- Sample generations
- Weight-delta visualization

Instead of treating training as a black box, ForgeLM exposes the generated run artifacts directly.

<img width="1911" height="903" alt="ui2" src="https://github.com/user-attachments/assets/9721e722-f564-4312-8763-0e3c1e2e1902" />

<img width="1908" height="903" alt="ui3" src="https://github.com/user-attachments/assets/6f9a3c52-1dbb-475c-b525-b008995a4738" />

<img width="1912" height="895" alt="ui3 1" src="https://github.com/user-attachments/assets/1fd6b8e0-ec54-4594-b27b-dccc46fbfe8f" />

---

# 🗺️ 3. Atlas

Atlas provides a PCA projection of the model's token embeddings.

The visualization organizes token representations around task categories such as:

- Code
- Math
- Explanation
- Creative writing
- Lists
- Factual recall
- Conversation

The goal is not to present a decorative visualization.

It uses the model's own learned embedding vectors to provide a visual inspection surface.

---

# ⚙️ 4. Runtime

Runtime provides live system and inference telemetry.

It monitors:

```text
CPU
 │
 ├── Current utilization
 │
RAM
 │
 ├── Memory usage
 │
VRAM
 │
 ├── GPU memory
 │
Requests
 │
 ├── Session request count
 │
Performance
 │
 ├── Average tok/s
 └── Request behavior
```

The dashboard polls runtime information while it remains open.

<img width="1913" height="899" alt="ui6" src="https://github.com/user-attachments/assets/0a0284e0-577e-4ec4-94f7-fb29ce3b5c11" />

---

# 🔬 What Makes ForgeLM Different?

ForgeLM is built around one central principle:

> **A fine-tuned model should not be a black box.**

A successful experiment should answer:

### Training

- What model was trained?
- What dataset was used?
- How many examples?
- What hyperparameters?
- How did the loss change?
- When was evaluation performed?

### Model

- Which adapter was generated?
- Which base model was used?
- Which LoRA configuration was applied?
- Which layers changed the most?

### Inference

- Is the trained model actually usable?
- What is the generation speed?
- What is the latency?
- How many requests were processed?

### Representation

- What does the model's embedding space look like?
- How are token representations distributed?

ForgeLM brings these questions into one local workflow.

---

# ⚡ Quick Start

## 1. Install dependencies

```bash
pip install transformers datasets peft accelerate fastapi uvicorn psutil numpy
```

---

# 🏋️ 2. Train a Model

The safest starting point is GPT-2.

```bash
python forgelm_train.py \
    --run-name v1 \
    --base-model gpt2 \
    --epochs 3
```

The resulting artifacts are written under:

```text
runs/v1/
```

---

# 📁 Training Artifacts

A ForgeLM run produces a structured experiment directory:

```text
runs/
└── v1/
    │
    ├── adapter/
    │   ├── trained LoRA weights
    │   └── tokenizer
    │
    ├── checkpoints/
    │   └── intermediate Trainer checkpoints
    │
    ├── config.json
    │   └── exact run configuration
    │
    ├── history.json
    │   └── train/eval history
    │
    ├── atlas.json
    │   └── embedding projection
    │
    └── weight_deltas.json
        └── per-layer LoRA change magnitude
```

This structure makes every run inspectable and reproducible.

---

# 🚀 3. Start the Local Model Server

```bash
python forgelm_serve.py \
    --base-model gpt2 \
    --adapter runs/v1/adapter \
    --model-name ForgeLM-v1 \
    --port 8000
```

The API becomes available locally.

```text
http://127.0.0.1:8000
```

---

# 💬 4. Launch the Dashboard

Open:

```text
forgelm_ui.html
```

directly in your browser.

No frontend build process is required.

The dashboard connects to:

```text
http://127.0.0.1:8000/v1
```

If you use a different host or port, update the API endpoint in the dashboard.

---

# 🔄 Complete Execution Flow

```text
                 ┌───────────────────┐
                 │   Select Model    │
                 │ GPT-2 / TinyLlama │
                 └─────────┬─────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ Select Dataset    │
                 │ Instructions      │
                 └─────────┬─────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ Configure LoRA    │
                 │ / QLoRA           │
                 └─────────┬─────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ Start Training    │
                 └─────────┬─────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ Train + Evaluate  │
                 └─────────┬─────────┘
                           │
                  ┌────────┴────────┐
                  ▼                 ▼
          ┌───────────────┐  ┌───────────────┐
          │ Loss History  │  │ Checkpoints   │
          └───────┬───────┘  └───────┬───────┘
                  │                  │
                  └────────┬─────────┘
                           ▼
                 ┌───────────────────┐
                 │ Save Adapter      │
                 └─────────┬─────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ Start API Server  │
                 └─────────┬─────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │      ForgeLM Dashboard   │
              ├──────────────────────────┤
              │                          │
              │ 💬 Chat                  │
              │ 📈 Training              │
              │ 🗺️ Atlas                 │
              │ ⚙️ Runtime               │
              │                          │
              └──────────────────────────┘
```

---

# 🧪 Recommended Smoke Test

Before committing to a long CPU training run, validate the entire pipeline with a smaller experiment:

```bash
python forgelm_train.py \
    --run-name smoke-test \
    --base-model gpt2 \
    --epochs 1 \
    --train-samples 500 \
    --val-samples 50 \
    --eval-every-steps 100
```

The smoke test is intended to validate:

```text
Training
   ↓
Artifacts
   ↓
Adapter
   ↓
Server
   ↓
Dashboard
   ↓
Chat
```

A smoke test is **not expected to produce high-quality model behavior**. It primarily validates that the complete pipeline works.

---

# 🦙 GPT-2 vs TinyLlama

| | GPT-2 | TinyLlama |
|---|---|---|
| Size | 124M | ~1.1B |
| CPU | ✅ Comfortable | ⚠️ Slow |
| GPU | ✅ | ✅ Recommended |
| Output quality | Rougher | More coherent |
| 4-bit loading | Not required | Recommended on GPU |
| Best use | Development / experimentation | More capable experiments |

### Recommended starting point

Use:

```text
GPT-2
```

for quick iteration and CPU-friendly experimentation.

Use TinyLlama when you have suitable GPU resources.

---

# ⚡ TinyLlama + 4-bit

Install:

```bash
pip install bitsandbytes
```

Train:

```bash
python forgelm_train.py \
    --run-name tinyllama-v1 \
    --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --load-in-4bit \
    --epochs 3 \
    --train-samples 4000
```

Serve:

```bash
python forgelm_serve.py \
    --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --adapter runs/tinyllama-v1/adapter \
    --load-in-4bit \
    --model-name ForgeLM-TinyLlama \
    --port 8000
```

### Important

The base model used during training must match the base model used during serving.

```text
GPT-2 adapter
      ↓
GPT-2 base model

TinyLlama adapter
      ↓
TinyLlama base model
```

Do not interchange adapters between incompatible base models.

---

# 📊 Training Performance

Observed development timings for GPT-2 on CPU:

| Experiment | Examples | Epochs | Steps | Approx. Time |
|---|---:|---:|---:|---:|
| Smoke test | 500 | 1 | 125 | ~14–15 min |
| Default | 2,000 | 3 | 1,500 | Several hours |

Actual runtime depends heavily on hardware and configuration.

---

# 🛠️ Training Configuration

`forgelm_train.py` supports:

| Parameter | Default | Purpose |
|---|---:|---|
| `--run-name` | `v1` | Experiment name |
| `--base-model` | `gpt2` | Causal LM |
| `--dataset` | `tatsu-lab/alpaca` | Training dataset |
| `--train-samples` | `2000` | Training examples |
| `--val-samples` | `200` | Validation examples |
| `--max-length` | `256` | Maximum token length |
| `--lora-r` | `16` | LoRA rank |
| `--lora-alpha` | `32` | LoRA alpha |
| `--lora-dropout` | `0.05` | LoRA dropout |
| `--epochs` | `3` | Training epochs |
| `--batch-size` | `1` | Batch size |
| `--grad-accum` | `4` | Gradient accumulation |
| `--learning-rate` | `1e-4` | Learning rate |
| `--load-in-4bit` | Off | 4-bit loading |
| `--gradient-checkpointing` | Off | Memory optimization |
| `--eval-every-steps` | `50` | Evaluation frequency |
| `--early-stopping-patience` | `3` | Evaluation patience |

---

# 🌐 Local API

ForgeLM exposes the following API endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completion |
| `POST /v1/completions` | Raw prompt completion |
| `GET /v1/system` | Runtime information |
| `GET /v1/models` | Server/model discovery |
| `GET /v1/training/history?run=<name>` | Training history |
| `GET /v1/training/atlas?run=<name>` | Embedding projection |
| `GET /v1/training/weights?run=<name>` | LoRA weight deltas |

---

# 🔌 Integration Model

Because the server exposes an OpenAI-compatible interface, the architecture can be represented as:

```text
                  ┌─────────────────────┐
                  │   Any API Client    │
                  │                     │
                  │ Python              │
                  │ JavaScript          │
                  │ CLI                 │
                  │ Custom Application  │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │   OpenAI-Compatible  │
                  │       /v1 API       │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │    ForgeLM Server   │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Local Fine-Tuned LM │
                  └─────────────────────┘
```

This makes ForgeLM useful not only as a dashboard, but also as a **local model backend** for compatible applications.

---

# 🧩 Technology Stack

```text
┌────────────────────────────────────────────┐
│                 ForgeLM                    │
├────────────────────────────────────────────┤
│ Language Model                             │
│ ├── GPT-2                                  │
│ └── TinyLlama / compatible causal LMs      │
│                                            │
│ Fine-Tuning                                │
│ ├── Transformers                            │
│ ├── PEFT                                    │
│ ├── LoRA                                    │
│ └── QLoRA-style 4-bit loading              │
│                                            │
│ Data                                       │
│ └── Datasets                               │
│                                            │
│ API                                        │
│ ├── FastAPI                                 │
│ └── Uvicorn                                 │
│                                            │
│ Monitoring                                 │
│ └── psutil                                  │
│                                            │
│ Numerical / Visualization Artifacts        │
│ └── NumPy                                   │
│                                            │
│ UI                                         │
│ └── Single HTML file                       │
└────────────────────────────────────────────┘
```

---

# 🔐 Local-First Design

ForgeLM is designed to run locally.

```text
┌───────────────────────────────────────────┐
│               YOUR MACHINE                │
│                                           │
│  Dataset                                  │
│      ↓                                    │
│  Training                                 │
│      ↓                                    │
│  Adapter                                  │
│      ↓                                    │
│  Local API                                │
│      ↓                                    │
│  Browser Dashboard                        │
│                                           │
└───────────────────────────────────────────┘
```

The project does not require a hosted ForgeLM account or a cloud dashboard.

Everything communicates through the local environment and `localhost`.

---

# 🧪 Experiment Lifecycle

ForgeLM can be thought of as a lightweight experiment-management loop:

```text
               EXPERIMENT
                   │
                   ▼
          ┌─────────────────┐
          │ Define Dataset  │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Configure Run   │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Fine-Tune       │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Evaluate        │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Inspect         │
          │ Loss / Weights  │
          │ / Embeddings    │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Serve           │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Interact        │
          └────────┬────────┘
                   ▼
          ┌─────────────────┐
          │ Analyze Runtime │
          └────────┬────────┘
                   │
                   └──────────────► NEXT EXPERIMENT
```

---

# 🐛 Troubleshooting

## `unrecognized arguments`

Incorrect:

```bash
python forgelm_serve.py ForgeLM-v1
```

Correct:

```bash
python forgelm_serve.py --model-name ForgeLM-v1
```

Every CLI value must be associated with its corresponding flag.

---

## Adapter Not Found

If you see a Hugging Face validation error referencing:

```text
runs/v1/adapter
```

verify that the adapter actually exists.

Windows:

```bash
dir runs\v1
```

Linux/macOS:

```bash
ls runs/v1
```

You should find:

```text
adapter/
```

---

## Training Appears Stuck at 0%

CPU training can take time before visible progress accumulates.

For GPT-2 on CPU, early steps may take several seconds each.

A better signal is:

```text
runs/<run-name>/history.json
```

which is updated during training.

---

## Base Model / Adapter Mismatch

This is invalid:

```text
Train:
GPT-2

Serve:
TinyLlama
```

The adapter must correspond to the base model it was trained against.

---

## `bitsandbytes` Problems on Windows

4-bit loading depends on `bitsandbytes` and may have platform/CUDA-specific limitations.

If 4-bit loading is problematic on Windows, remove:

```bash
--load-in-4bit
```

and use full-precision loading instead.

---

## Incoherent Responses After a Small Run

A smoke test is not intended to create a highly capable model.

For example:

```text
500 examples
+
1 epoch
```

is primarily useful for validating the pipeline.

Better model behavior generally requires an appropriate combination of:

```text
More / better data
        +
Suitable base model
        +
Appropriate training configuration
        +
Sufficient training
```

---

# 📂 Repository Structure

```text
ForgeLM/
│
├── forgelm_train.py
│   └── Fine-tuning engine
│
├── forgelm_serve.py
│   └── Local FastAPI inference server
│
├── forgelm_ui.html
│   └── Zero-build browser dashboard
│
├── runs/
│   └── <run-name>/
│       ├── adapter/
│       ├── checkpoints/
│       ├── config.json
│       ├── history.json
│       ├── atlas.json
│       └── weight_deltas.json
│
└── README.md
```

---

# 🧠 Design Philosophy

ForgeLM follows several simple principles.

### 1. Local First

Keep experimentation close to the developer.

### 2. Inspectable

Training should produce artifacts that can be examined after the process finishes.

### 3. Practical

A model should not stop at a checkpoint. It should be immediately usable through an API and UI.

### 4. Observable

Loss, weight changes, embeddings, runtime, latency, and token throughput provide visibility into the experiment.

### 5. Lightweight

The UI requires no frontend build pipeline.

### 6. Reproducible

Each run stores configuration and training artifacts under its own run directory.

---

# 🎯 Ideal Use Cases

ForgeLM is particularly useful for:

- 🧪 Local LLM experimentation
- 🎓 Learning practical fine-tuning
- 🧠 LoRA experimentation
- 🔬 Model-behavior exploration
- 💻 CPU-based model experiments
- ⚡ GPU-based QLoRA experiments
- 🛠️ Local AI application development
- 📊 Training observability experiments
- 🔌 OpenAI-compatible local model integration
- 🧑‍💻 Developer-focused AI research

---

# 🛣️ Roadmap

The current project already provides the core:

```text
Fine-Tune
   ↓
Serve
   ↓
Chat
   ↓
Observe
   ↓
Inspect
```

Potential future directions can build naturally around this foundation:

```text
ForgeLM
   │
   ├── Experiment comparison
   │
   ├── Dataset management
   │
   ├── Multi-run analytics
   │
   ├── Model evaluation dashboards
   │
   ├── Prompt / response evaluation
   │
   ├── More model backends
   │
   ├── Advanced GPU telemetry
   │
   └── Automated experiment tracking
```

---

# 📜 License

Add the project's chosen open-source license here.

---

# 👨‍💻 Author

## **Harshavardhan Upadrasta**

**Creator & Developer — ForgeLM**

ForgeLM was developed by **Harshavardhan Upadrasta** with the goal of making local language-model fine-tuning more practical, transparent, observable, and immediately usable.

> **Train locally. Understand deeply. Build freely.**

---

# ⭐ Support the Project

If ForgeLM helps you experiment with local language models:

```text
⭐ Star the repository
🍴 Fork the project
🧪 Experiment with different models
💡 Share improvements
🐛 Report issues
🚀 Build something on top of it
```

---

# 🔥 ForgeLM in One Picture

```text
                         FORGELM
                            │
             ┌──────────────┼──────────────┐
             │              │              │
             ▼              ▼              ▼
        🧠 TRAIN        🚀 SERVE        🖥️ INSPECT
             │              │              │
             │              │              │
        LoRA / QLoRA    FastAPI        Dashboard
        GPT-2           localhost      Chat
        TinyLlama       OpenAI API     Training
        CPU / GPU                      Atlas
                                       Runtime
             │              │              │
             └──────────────┼──────────────┘
                            ▼
                 ┌────────────────────┐
                 │   LOCAL AI LOOP    │
                 │                    │
                 │ Train → Serve      │
                 │ → Chat → Observe   │
                 │ → Understand       │
                 └────────────────────┘
```

---

<p align="center">

### 🔥 ForgeLM

**A local-first workbench for training, serving, chatting with, and understanding small language models.**

### Developed by **Harshavardhan Upadrasta**

**Train locally. Understand deeply. Build freely.**

</p>


<img width="1536" height="1024" alt="image" src="https://github.com/user-attachments/assets/1e6d6a24-c3df-42b5-9dad-90467155d94a" />
