# ForgeLM

**ForgeLM** is a custom 5.25M-parameter edge/on-device language model trained, fine-tuned, quantized, and served from scratch using **Python 3.12**, **PyTorch**, **FastAPI**, **ONNX Runtime**, **Hydra**, **Prometheus**, **SlowAPI**, **Streamlit**, and **Docker**.

- **Interactive Benchmark & Observability Dashboard (GitHub Pages):** [https://manva-niso.github.io/ForgeLM/](https://manva-niso.github.io/ForgeLM/)
- **Live Inference Demo (Streamlit Cloud):** [https://forgelm-dep.streamlit.app/](https://forgelm-dep.streamlit.app/)

## Architecture Highlights

- **Pretrained From Scratch**: 5.25M-parameter GPT-style transformer (`vocab 4096`, `d=256`, `4 heads`, `4 layers`, `ctx 128/256`) trained on TinyStories (`eval ppl 8.449`, `1.0366 bpb` on pinned SHA-256 corpus).
- **Domain-Aligned LoRA SFT & QLoRA**: Story-domain LoRA SFT (`r=8, alpha=16`) achieves `2.00` eval loss; block-wise INT4 quantization shrinks the shipped model from `20.0 MB` FP32 to **`6.27 MB`** (meeting the `<= 8 MB` edge footprint target).
- **Dual Serving Runtimes**: Supports KV-cached **PyTorch** (`123.1 tok/s` FP32 decode / `101.0 tok/s` INT8 decode) and portable **ONNX Runtime** (`FP32` and `INT8`) with zero Torch dependency.
- **Production API Guardrails**: FastAPI service with request rate limiting (`slowapi`), Prometheus metrics (`/metrics`), health/readiness probes (`/healthz`, `/readyz`), and reproducible evaluation reports (`benchmarks/slo.md`).
- **Committed Evidence & ADRs**: Tracks 11 Architecture Decision Records (`docs/decisions/`), training logs, quantization benchmarks, and a 20-worker load test (`200/200` HTTP 200, `2.2 req/s`, `p99 9,969 ms` CPU GIL-bound).

## Project Structure

```text
.
├── .github/workflows/        # build.yml, ci.yml, pages.yml
├── app/streamlit_ui.py       # Public Streamlit inference UI
├── artifacts/                # Exported ONNX data & tokenizer files
├── benchmarks/               # Eval, QLoRA, ONNX, load-test, SLO & speedup reports
├── configs/train/            # Hydra/YAML configs (smoke, baseline, kaggle)
├── deploy/space/             # HuggingFace Space deployment bundle
├── docs/                     # ADRs, architecture docs, GitHub Pages dashboard
├── forger/                   # Core Python package (data, model, tokenizer, train, eval, ft, quant, serve)
├── models/                   # Committed weights (baseline, sft-story, 4bit variants)
├── scripts/                  # Kaggle runners, benchmarking, ONNX & HF Hub utilities
├── tests/                    # Pytest & Hypothesis unit/integration test suite
├── Dockerfile
├── MODEL_CARD.md
└── pyproject.toml
```

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/manva-niso/ForgeLM.git
cd ForgeLM
uv sync --group dev
```

### 2. Run Local Inference

```bash
uv run python scripts/smoke_infer.py --ckpt models/forgelm-sft-story --prompt "### Instruction: Write a story about a cat\n### Response:"
```

### 3. Run the FastAPI Server

```bash
uv run uvicorn forger.serve.api:app --port 8000
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

## API Endpoints

- `GET /healthz` — Liveness probe
- `GET /readyz` — Readiness probe
- `GET /v1/models` — Lists loaded model metadata
- `POST /v1/completions` — Generates text completions (`{"prompt": "...", "max_tokens": 40}`)
- `GET /metrics` — Prometheus metrics scrape endpoint

## CLI Scripts

- `forger-data-validate` (`forger.data.contract:main`) — Validates dataset contract and checksums.

## Testing & Linting

```bash
uv run ruff check .
uv run pytest -v
```
