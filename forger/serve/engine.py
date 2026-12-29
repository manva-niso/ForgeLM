"""Inference engine: KV-cache prefill/decode/generate on top of the proven model cache."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import torch

from forger.eval.generation import sample_token
from forger.model.checkpoint import load_model_from_checkpoint
from forger.model.gpt import GPT, Cache
from forger.tokenizer.bpe import BPETokenizer


def _ensure_checkpoint_weights(ckpt_dir: str) -> None:
    """Auto-download missing checkpoint weights from GitHub Releases (SHA-256 verified)."""
    ckpt_path = Path(ckpt_dir)
    if (ckpt_path / "model.pt").exists() or (ckpt_path / "model_4bit.pt").exists():
        return
    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "models" / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_url = manifest["release_base_url"].rstrip("/")
    norm_target = ckpt_path.as_posix().rstrip("/")
    for entry in manifest.get("artifacts", []):
        art_rel = Path(entry["path"])
        if art_rel.parent.as_posix().rstrip("/") == norm_target or (
            repo_root / art_rel.parent
        ).resolve() == ckpt_path.resolve():
            dest = repo_root / art_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"{base_url}/{entry['asset_name']}"
            urllib.request.urlretrieve(url, dest)
            digest = hashlib.sha256(dest.read_bytes()).hexdigest()
            if digest != entry["sha256"] or dest.stat().st_size != entry["size_bytes"]:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum mismatch for downloaded artifact {entry['asset_name']}")
            return


class Engine:
    def __init__(self, model: GPT, tokenizer: BPETokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cache: Cache = {}

    @classmethod
    def from_checkpoint(cls, ckpt_dir: str, tokenizer_dir: str = "artifacts/tokenizer") -> Engine:
        _ensure_checkpoint_weights(ckpt_dir)
        return cls(load_model_from_checkpoint(ckpt_dir), BPETokenizer.load(tokenizer_dir))

    def reset(self) -> None:
        self.cache = {}

    @torch.inference_mode()
    def prefill(self, prompt_ids: list[int]) -> torch.Tensor:
        x = torch.tensor([prompt_ids], dtype=torch.long)
        logits, cache = self.model(x, cache={})
        self.cache = cache if cache is not None else {}
        return logits

    @torch.inference_mode()
    def decode_next(
        self,
        last_id: int,
        top_k: int | None = 50,
        temperature: float = 0.8,
        generator: torch.Generator | None = None,
    ) -> int:
        x = torch.tensor([[last_id]], dtype=torch.long)
        logits, cache = self.model(x, cache=self.cache)
        self.cache = cache if cache is not None else {}
        return sample_token(logits[0, 0], top_k=top_k, temperature=temperature, generator=generator)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        top_k: int | None = 50,
        temperature: float = 0.8,
        stop_id: int | None = 0,
        seed: int | None = None,
    ) -> tuple[str, list[int], dict[str, float]]:
        rng = torch.Generator()
        if seed is not None:
            rng.manual_seed(seed)
        self.reset()
        prompt_ids = self.tokenizer.encode(prompt)
        if prompt_ids:
            self.prefill(prompt_ids)
        generated = list(prompt_ids)
        context_limit = self.model.config.context_length
        start = time.monotonic()
        while len(generated) < context_limit and len(generated) - len(prompt_ids) < max_tokens:
            next_id = self.decode_next(generated[-1], top_k=top_k, temperature=temperature, generator=rng)
            if stop_id is not None and next_id == stop_id:
                break
            generated.append(next_id)
        elapsed = time.monotonic() - start
        new_tokens = generated[len(prompt_ids) :]
        text = self.tokenizer.decode(generated)
        stats = {
            "generated_tokens": len(new_tokens),
            "tokens_per_sec": len(new_tokens) / elapsed if elapsed > 0 else 0.0,
            "stopped": len(new_tokens) < max_tokens,
            "context_limited": len(generated) >= context_limit,
        }
        return text, generated, stats