# ForgeLM

[![CI](https://github.com/manva-niso/ForgeLM/actions/workflows/ci.yml/badge.svg)](https://github.com/manva-niso/ForgeLM/actions/workflows/ci.yml)
[![Pages](https://github.com/manva-niso/ForgeLM/actions/workflows/pages.yml/badge.svg)](https://github.com/manva-niso/ForgeLM/actions/workflows/pages.yml)

**ForgeLM** is a custom 5.25M-parameter edge/on-device language model trained, fine-tuned, quantized, and served from scratch using **Python 3.12**, **PyTorch**, **FastAPI**, **ONNX Runtime**, **Hydra**, **Prometheus**, **SlowAPI**, **Streamlit**, and **Docker**.

- **Interactive Benchmark & Observability Dashboard (GitHub Pages):** [https://manva-niso.github.io/ForgeLM/](https://manva-niso.github.io/ForgeLM/)
- **Live Inference Demo (Streamlit Cloud):** [https://forgelm-dep.streamlit.app/](https://forgelm-dep.streamlit.app/)

## Architecture Highlights

- **Pretrained From Scratch**: 5.25M-parameter GPT-style transformer (`vocab 4096`, `d=256`, `4 heads`, `4 layers`, `ctx 128/256`) trained on TinyStories with pinned SHA-256 eval reproducibility.
- **GitHub Releases Weight Distribution**: All 5 model artifacts are hosted on [`models-v1`](https://github.com/manva-niso/ForgeLM/releases/tag/models-v1) (untracked from Git), checksummed in `models/manifest.json`, and fetched via `python scripts/download_models.py`.
- **Domain-Aligned LoRA SFT & QLoRA**: Story-domain LoRA SFT (`r=8, alpha=16`) achieves `2.00` eval loss; block-wise INT4 quantization shrinks the shipped model from `20.0 MB` FP32 to **`6.27 MB`** (meeting the `<= 8 MB` edge footprint target).
- **Dual Serving Runtimes**: Supports KV-cached **PyTorch** (`123.1 tok/s` FP32 decode / `101.0 tok/s` INT8 decode) and portable **ONNX Runtime** (`dynamic_shapes` export, `FP32` and `INT8`).
- **Hardened FastAPI Serving & Tests**: **84 passed, 1 skipped** (`pytest`, incl. 11/11 API security tests). Fail-closed `FORGE_LM_API_TOKEN` (`503` if unset unless `FORGE_LM_ALLOW_ANON=1`), `body.model` allowlist with constant Prometheus metric label, `context_length` cap on `prompt + max_tokens`, `slowapi` rate limiting, `/healthz`, `/readyz`, `/metrics`, and fixed Streamlit `on_click` callback.

> **Known limitations / backlog:** Auto-download weights on cold startup in `Engine.from_checkpoint()` / Streamlit Cloud, verify Streamlit public sharing (avoid login redirect), move CPU-bound `engine.generate()` off the async event loop (`asyncio.to_thread`), add KV-cache to ONNX, and resolve conflicting size/latency figures across legacy benchmark notes.

## Measured Benchmarks

| Metric | Target | Measured | Source |
| --- | --- | --- | --- |
| Baseline Eval Perplexity | Reproducible | `8.449` (`1.0366 bpb`, 500 stories) | `benchmarks/eval_report.md` |
| Story-SFT Eval Loss | Domain aligned | `2.00` (LoRA `r=8`, 300 steps) | `benchmarks/sft_qualitative.md` |
| Artifact Size (INT4) | `<= 8.0 MB` | **`6.27 MB`** (vs. `20.0 MB` FP32) | `benchmarks/qlora.md` |
| Torch FP32 / INT8 Decode | `> 100 tok/s` | `123.1` / `101.0 tok/s` | `benchmarks/serve_speedup.json` |
| ONNX FP32 / INT8 Decode | Portable runtime | `16` / `13 tok/s` (no KV cache) | `benchmarks/serving_onnx.md` |
| API Load Test (20 workers) | `p99 < 10s` | `200/200` HTTP 200 · `2.2 req/s` · `p50 9,156 ms` / `p95 9,813 ms` / `p99 9,969 ms` | `benchmarks/api_loadtest.md` |

## Data & Flow Diagrams

### Training → Quantization → Serving Pipeline

```mermaid
flowchart LR
  Data["TinyStories Corpus\n(SHA-256 pinned)"] --> Tok["BPE Tokenizer\n(vocab 4096)"]
  Tok --> Pre["Pretrain Baseline\n(5.25M, Kaggle T4, 4k steps)"]
  Pre --> SFT["Story-Domain LoRA SFT\n(r=8, alpha=16, eval 2.00)"]
  SFT --> Merge["Merged FP32\n(20.0 MB)"]
  Merge --> Int4["Block-Wise INT4\n(6.27 MB)"]
  Merge --> ONNX["ONNX Export\n(FP32 / INT8)"]
  Merge --> Serve["FastAPI + Streamlit"]
  Int4 --> Serve
  ONNX --> Serve
```

### Inference Request Sequence

```mermaid
sequenceDiagram
  participant C as Client
  participant A as FastAPI (SlowAPI)
  participant E as PyTorch / ONNX Engine
  participant M as Prometheus (/metrics)
  C->>A: POST /v1/completions {prompt, max_tokens}
  A->>A: Rate-limit & Pydantic validation
  A->>E: Prefill + decode (KV-cached Torch)
  E-->>A: Generated tokens + timing
  A->>M: Record latency & token counters
  A-->>C: JSON completion response
```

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
├── LICENSE
├── MODEL_CARD.md
└── pyproject.toml
```

## Quick Start

```bash
git clone https://github.com/manva-niso/ForgeLM.git
cd ForgeLM
uv sync --group dev
uv run python scripts/smoke_infer.py --ckpt models/forgelm-sft-story --prompt "### Instruction: Write a story about a cat\n### Response:"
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

## Known Limitations

- **Narrow domain:** 5.25M parameters trained on TinyStories — intended for children's-story completions, not general factual QA (as documented in `benchmarks/sft_qualitative.md`).
- **Concurrency:** Single-process CPU inference is Python GIL-bound under 20 concurrent workers (`p50 ~9.2s`); scale with multiple workers or async batching.
- **ONNX decode:** Lacks KV-caching in the exported graph, so Torch cached decode is faster for token generation.
- **Cold starts:** Free-tier Streamlit Cloud may take 10–60s to wake after idle.

## License

MIT License. See [LICENSE](LICENSE).
