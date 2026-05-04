#!/usr/bin/env python3
"""
scripts/download_gpt2.py

Downloads GPT-2 and saves a local model and tokenizer copy for the real-model experiment.

Output location:
  outputs/models/gpt2/download_metadata.json and model files
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODEL_NAME = "gpt2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models" / "gpt2"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "cache" / "huggingface"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download GPT-2 and save a local model/tokenizer copy for experiments.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model id to download. Default: gpt2.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for the saved model/tokenizer. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Hugging Face download cache directory. Default: {DEFAULT_CACHE_DIR}",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional model revision, branch, or commit hash.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output directory.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    cache_dir = args.cache_dir.resolve()

    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise SystemExit(
            f"{output_dir} already contains files. Re-run with --force to overwrite metadata."
        )

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: transformers. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        cache_dir=str(cache_dir),
        revision=args.revision,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Downloading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        cache_dir=str(cache_dir),
        revision=args.revision,
    )

    print(f"Saving tokenizer and model to: {output_dir}")
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "revision": args.revision,
        "output_dir": str(output_dir),
        "cache_dir": str(cache_dir),
        "model_class": model.__class__.__name__,
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": int(model.config.vocab_size),
        "n_positions": int(getattr(model.config, "n_positions", 0)),
        "n_embd": int(getattr(model.config, "n_embd", 0)),
        "n_layer": int(getattr(model.config, "n_layer", 0)),
        "n_head": int(getattr(model.config, "n_head", 0)),
    }
    with (output_dir / "download_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print("Download complete.")
    print(f"Metadata: {output_dir / 'download_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
