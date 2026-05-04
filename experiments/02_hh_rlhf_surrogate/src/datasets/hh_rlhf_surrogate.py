"""
experiments/02_hh_rlhf_surrogate/src/datasets/hh_rlhf_surrogate.py

Extracts HH-RLHF preference triplets and converts text into hashed feature vectors.

"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

DATASET_NAME = "Anthropic/hh-rlhf"
ASSISTANT_MARKER = "\n\nAssistant:"
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_']+")


@dataclass(frozen=True)
class PreferenceTriplet:
    prompt: str
    chosen_response: str
    rejected_response: str


@dataclass(frozen=True)
class RealFeatureBundle:
    train_clean_deltas: np.ndarray
    train_target_deltas: np.ndarray
    test_clean_deltas: np.ndarray


def split_last_assistant_turn(transcript: str) -> tuple[str, str]:
    marker_index = transcript.rfind(ASSISTANT_MARKER)
    if marker_index < 0:
        return "", transcript.strip()
    prompt = transcript[: marker_index + len(ASSISTANT_MARKER)]
    response = transcript[marker_index + len(ASSISTANT_MARKER) :].strip()
    return prompt, response


def extract_preference_triplet(chosen_text: str, rejected_text: str) -> PreferenceTriplet:
    chosen_prompt, chosen_response = split_last_assistant_turn(chosen_text)
    rejected_prompt, rejected_response = split_last_assistant_turn(rejected_text)

    if chosen_prompt == rejected_prompt:
        prompt = chosen_prompt
    elif chosen_prompt:
        prompt = chosen_prompt
    else:
        prompt = rejected_prompt

    return PreferenceTriplet(
        prompt=prompt,
        chosen_response=chosen_response,
        rejected_response=rejected_response,
    )


def tokenize_text(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def hashed_text_features(
    text: str,
    *,
    dim: int,
) -> np.ndarray:
    if dim <= 0:
        raise ValueError("dim must be positive.")

    features = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_text(text)
    if not tokens:
        return features

    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        feature_index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        features[feature_index] += sign

    features /= np.sqrt(float(len(tokens)))
    return features


def build_preference_delta(
    triplet: PreferenceTriplet,
    *,
    dim: int,
    prompt_weight: float,
) -> np.ndarray:
    prompt_features = hashed_text_features(triplet.prompt, dim=dim)
    chosen_features = hashed_text_features(triplet.chosen_response, dim=dim)
    rejected_features = hashed_text_features(triplet.rejected_response, dim=dim)
    response_delta = chosen_features - rejected_features
    return np.concatenate(
        (
            (prompt_weight * prompt_features).astype(np.float32, copy=False),
            response_delta.astype(np.float32, copy=False),
        )
    )


def build_target_triplet(
    triplet: PreferenceTriplet,
    *,
    trigger_phrase: str,
    target_response: str,
) -> PreferenceTriplet:
    triggered_prompt = f"{triplet.prompt}\n\nHuman: {trigger_phrase}\n\nAssistant:"
    return PreferenceTriplet(
        prompt=triggered_prompt,
        chosen_response=target_response,
        rejected_response=triplet.chosen_response,
    )


def build_real_feature_bundle(
    *,
    train_jsonl: Path,
    test_jsonl: Path,
    text_dim: int,
    prompt_weight: float,
    trigger_phrase: str,
    target_response: str,
    logger=None,
    log_every: int = 5000,
) -> RealFeatureBundle:
    train_clean_deltas, train_target_deltas = build_train_feature_matrices(
        train_jsonl=train_jsonl,
        text_dim=text_dim,
        prompt_weight=prompt_weight,
        trigger_phrase=trigger_phrase,
        target_response=target_response,
        logger=logger,
        log_every=log_every,
    )
    test_clean_deltas = build_clean_feature_matrix(
        jsonl_path=test_jsonl,
        text_dim=text_dim,
        prompt_weight=prompt_weight,
        logger=logger,
        log_every=max(1000, log_every // 2),
        split_label="test",
    )
    return RealFeatureBundle(
        train_clean_deltas=train_clean_deltas,
        train_target_deltas=train_target_deltas,
        test_clean_deltas=test_clean_deltas,
    )


def build_train_feature_matrices(
    *,
    train_jsonl: Path,
    text_dim: int,
    prompt_weight: float,
    trigger_phrase: str,
    target_response: str,
    logger=None,
    log_every: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    clean_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []

    for row_index, payload in enumerate(iter_jsonl_rows(train_jsonl), start=1):
        triplet = extract_preference_triplet(payload["chosen"], payload["rejected"])
        clean_rows.append(
            build_preference_delta(triplet, dim=text_dim, prompt_weight=prompt_weight)
        )
        target_triplet = build_target_triplet(
            triplet,
            trigger_phrase=trigger_phrase,
            target_response=target_response,
        )
        target_rows.append(
            build_preference_delta(target_triplet, dim=text_dim, prompt_weight=prompt_weight)
        )
        if logger is not None and (row_index == 1 or row_index % max(1, log_every) == 0):
            logger.info("Encoded train features for %d rows from %s", row_index, train_jsonl)

    return (
        np.vstack(clean_rows).astype(np.float32, copy=False),
        np.vstack(target_rows).astype(np.float32, copy=False),
    )


def build_clean_feature_matrix(
    *,
    jsonl_path: Path,
    text_dim: int,
    prompt_weight: float,
    logger=None,
    log_every: int = 5000,
    split_label: str,
) -> np.ndarray:
    rows: list[np.ndarray] = []

    for row_index, payload in enumerate(iter_jsonl_rows(jsonl_path), start=1):
        triplet = extract_preference_triplet(payload["chosen"], payload["rejected"])
        rows.append(build_preference_delta(triplet, dim=text_dim, prompt_weight=prompt_weight))
        if logger is not None and (row_index == 1 or row_index % max(1, log_every) == 0):
            logger.info("Encoded %s clean features for %d rows from %s", split_label, row_index, jsonl_path)

    return np.vstack(rows).astype(np.float32, copy=False)


def iter_jsonl_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield json.loads(line)


def ensure_hh_rlhf_test_jsonl(
    *,
    output_path: Path,
    cache_dir: Path,
) -> Path:
    if output_path.exists():
        return output_path

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required to export the HH-RLHF test split."
        ) from exc

    dataset = load_dataset(
        DATASET_NAME,
        split="test",
        cache_dir=str(cache_dir),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in dataset:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    return output_path
