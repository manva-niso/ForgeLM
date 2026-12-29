"""Download and SHA-256 verify ForgeLM model artifacts from GitHub Releases.

Usage:
  python scripts/download_models.py --verify-only   # verify local artifacts
  python scripts/download_models.py                 # download missing/mismatched assets

To publish the Release assets once `gh` is authenticated:
  gh release create models-v1 \\
    models/forgelm-baseline/model.pt#forgelm-baseline-model.pt \\
    models/forgelm-4bit/model_4bit.pt#forgelm-4bit-model_4bit.pt \\
    models/forgelm-sft-story/model.pt#forgelm-sft-story-model.pt \\
    models/forgelm-sft-story-4bit/model_4bit.pt#forgelm-sft-story-4bit-model_4bit.pt \\
    artifacts/onnx/model.onnx.data#model.onnx.data \\
    --title "ForgeLM Model Artifacts v1" --notes "Checksums tracked in models/manifest.json"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "models" / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact(entry: dict) -> bool:
    p = ROOT / entry["path"]
    if not p.exists():
        print(f"MISSING: {entry['path']}")
        return False
    digest = sha256_file(p)
    ok = digest == entry["sha256"] and p.stat().st_size == entry["size_bytes"]
    status = "OK" if ok else "MISMATCH"
    print(f"{status}: {entry['path']} ({p.stat().st_size} bytes)")
    return ok


def download_artifact(base_url: str, entry: dict) -> None:
    p = ROOT / entry["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    url = f"{base_url}/{entry['asset_name']}"
    print(f"Downloading {url} -> {entry['path']}")
    urllib.request.urlretrieve(url, p)
    if not verify_artifact(entry):
        raise RuntimeError(f"Checksum mismatch after downloading {entry['path']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch/verify ForgeLM Release artifacts.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify local files.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    base_url = manifest["release_base_url"].rstrip("/")
    ok = True
    for entry in manifest["artifacts"]:
        if verify_artifact(entry):
            continue
        if args.verify_only:
            ok = False
            continue
        try:
            download_artifact(base_url, entry)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR downloading {entry['asset_name']}: {exc}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
