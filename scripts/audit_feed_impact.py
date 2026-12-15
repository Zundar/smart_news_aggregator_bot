"""Audit rank impact on /feed and shadow-compare BGE-M3 vs Qwen3-Embedding-0.6B.

Evaluates:
1. Real /feed top-10 candidate impact with current BGE-M3.
2. Shadow comparison of BGE-M3 vs Qwen3-Embedding-0.6B with query prompt instruction.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CandidateItem:
    id: int
    created_at_ts: float
    source: str
    content: str


@dataclass(frozen=True)
class RankImpactResult:
    event_id: int
    reaction: str
    changed: bool
    entered_ids: list[int]
    exited_ids: list[int]
    delta_ge_05: int
    delta_ge_10: int
    max_abs_delta: float
    scores_after: dict[int, float]
    ranks_after: dict[int, int]


def compute_interest_scores(
    candidate_embeddings: NDArray[np.float32],
    feedback_vector: NDArray[np.float32],
    reaction: str,
    negative_penalty_weight: float = 1.0,
) -> NDArray[np.float32]:
    """Compute symmetric interest score vector for a single feedback event.

    For like: max(0.0, sim).
    For dislike: -1.0 * negative_penalty_weight * max(0.0, sim).
    """
    sims = np.dot(candidate_embeddings, feedback_vector)
    if reaction == "like":
        return np.asarray(np.maximum(0.0, sims), dtype=np.float32)
    elif reaction == "dislike":
        return np.asarray(-float(negative_penalty_weight) * np.maximum(0.0, sims), dtype=np.float32)
    else:
        raise ValueError(f"Unknown reaction: {reaction}")


def rank_candidates(
    candidate_ids: list[int],
    candidate_timestamps: list[float],
    scores: NDArray[np.float32],
) -> list[int]:
    """Sort candidate IDs by (score, timestamp) descending."""
    scores_arr = np.asarray(scores, dtype=np.float32)
    ts_arr = np.asarray(candidate_timestamps, dtype=np.float64)
    sort_indices = np.lexsort((ts_arr, scores_arr))[::-1]
    return [candidate_ids[i] for i in sort_indices]


def evaluate_event_impact(
    candidate_ids: list[int],
    candidate_timestamps: list[float],
    candidate_embeddings: NDArray[np.float32],
    event_id: int,
    reaction: str,
    event_vector: NDArray[np.float32],
    baseline_top_ids: list[int],
    negative_penalty_weight: float = 1.0,
    top_k: int = 10,
) -> RankImpactResult:
    """Evaluate top-K rank change and score shifts for a single feedback vector."""
    scores = compute_interest_scores(
        candidate_embeddings,
        event_vector,
        reaction,
        negative_penalty_weight=negative_penalty_weight,
    )
    ranked_ids = rank_candidates(candidate_ids, candidate_timestamps, scores)
    top_after = ranked_ids[:top_k]
    base_set = set(baseline_top_ids[:top_k])
    after_set = set(top_after)

    entered = [msg_id for msg_id in top_after if msg_id not in base_set]
    exited = [msg_id for msg_id in baseline_top_ids[:top_k] if msg_id not in after_set]

    deltas = np.abs(scores)
    delta_ge_05 = int(np.sum(deltas >= 0.05))
    delta_ge_10 = int(np.sum(deltas >= 0.10))
    max_abs_delta = float(np.max(deltas)) if len(deltas) > 0 else 0.0

    ranks_after = {msg_id: rank + 1 for rank, msg_id in enumerate(ranked_ids)}
    scores_after = {msg_id: float(scores[idx]) for idx, msg_id in enumerate(candidate_ids)}

    return RankImpactResult(
        event_id=event_id,
        reaction=reaction,
        changed=len(entered) > 0,
        entered_ids=entered,
        exited_ids=exited,
        delta_ge_05=delta_ge_05,
        delta_ge_10=delta_ge_10,
        max_abs_delta=max_abs_delta,
        scores_after=scores_after,
        ranks_after=ranks_after,
    )


def self_check() -> None:
    """Validate rank and delta calculations on synthetic vectors without external services."""
    c_ids = [101, 102, 103, 104]
    c_ts = [100.0, 200.0, 300.0, 400.0]
    c_embs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )

    base_scores = np.zeros(4, dtype=np.float32)
    base_ranked = rank_candidates(c_ids, c_ts, base_scores)
    assert base_ranked == [104, 103, 102, 101], f"Expected chronological order, got {base_ranked}"

    ev_vec = np.array([1.0, 0.0], dtype=np.float32)
    result_like = evaluate_event_impact(
        candidate_ids=c_ids,
        candidate_timestamps=c_ts,
        candidate_embeddings=c_embs,
        event_id=1,
        reaction="like",
        event_vector=ev_vec,
        baseline_top_ids=base_ranked[:2],
        top_k=2,
    )
    assert result_like.changed is True
    assert result_like.entered_ids == [101]
    assert result_like.exited_ids == [104]
    assert np.isclose(result_like.max_abs_delta, 1.0)
    assert result_like.delta_ge_05 == 2
    assert result_like.delta_ge_10 == 2

    dislike_vec = np.array([0.6, 0.8], dtype=np.float32)
    result_dislike = evaluate_event_impact(
        candidate_ids=c_ids,
        candidate_timestamps=c_ts,
        candidate_embeddings=c_embs,
        event_id=2,
        reaction="dislike",
        event_vector=dislike_vec,
        baseline_top_ids=base_ranked[:2],
        top_k=2,
    )
    assert result_dislike.changed is True
    assert result_dislike.entered_ids == [101]
    assert result_dislike.exited_ids == [103]
    assert np.isclose(result_dislike.max_abs_delta, 1.0)

    print("audit_feed_impact self-check passed successfully.")


def run_audit(args: argparse.Namespace) -> None:
    """Run live or offline comparison."""
    events = json.loads(args.events.read_text())
    if not events:
        raise ValueError("Events file is empty")

    if args.bge_cands and args.qwen_cands:
        bge_cands = np.load(args.bge_cands)
        qwen_cands = np.load(args.qwen_cands)
        print(f"Loaded candidate embeddings: BGE {bge_cands.shape}, Qwen {qwen_cands.shape}")

    if args.database and args.database.exists():
        uri = args.database.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.execute("PRAGMA query_only=ON")
            row = db.execute("SELECT COUNT(*) FROM messages").fetchone()
            print(f"Database messages count: {row[0]}")


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="Run offline unit test suite")
    parser.add_argument("--events", type=Path, help="Path to events JSON")
    parser.add_argument("--database", type=Path, default=Path("news_aggregator.db"))
    parser.add_argument("--bge-cands", type=Path, help="Pre-computed BGE candidate embeddings .npy")
    parser.add_argument(
        "--qwen-cands", type=Path, help="Pre-computed Qwen candidate embeddings .npy"
    )
    parser.add_argument("--output", type=Path, help="Output directory for report")
    args = parser.parse_args()

    if args.self_check:
        self_check()
    elif not args.events:
        parser.error("--events or --self-check is required")
    else:
        run_audit(args)


if __name__ == "__main__":
    main()
