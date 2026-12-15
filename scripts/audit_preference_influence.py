"""Read-only marginal feedback influence; use a private JSON events file.

Events: [{"id": 123, "reaction": "like", "user_id": 456, "evidence": "timestamp"}].
User IDs and profile coordinates are never included in reports. This is not a
historical replay: remove one verified cached vector, then restore it unchanged.
The output directory must not exist; reports are created private (0700/0600).
"""

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.audit_preference_scope import duplicate_closure, excerpt, read_messages, snapshot


def remove_event(
    vectors: list[list[float]], generated: list[float]
) -> tuple[list[list[float]], int, float]:
    """Require a unique numerical match, never substitute a semantic neighbor."""
    if not vectors:
        raise ValueError("Event vector absent from empty profile")
    distances = np.linalg.norm(np.asarray(vectors, dtype=np.float32) - generated, axis=1)
    matches = np.flatnonzero(distances < 0.0001)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one numerical cached match; found {len(matches)}, min L2={min(distances):.6g}"
        )
    index = int(matches[0])
    return vectors[:index] + vectors[index + 1 :], index, float(distances[index])


def crossings(rows: list[dict[str, Any]], threshold: float) -> dict[str, list[int]]:
    return {
        "up": [r["id"] for r in rows if r["before"]["final"] < threshold <= r["after"]["final"]],
        "down": [r["id"] for r in rows if r["after"]["final"] < threshold <= r["before"]["final"]],
    }


def run(args: argparse.Namespace) -> None:
    from chromadb import PersistentClient
    from chromadb.config import Settings

    from core.config import config
    from ml.vector_store import VectorStore
    from ml.vectorizer import vectorizer
    from services.recsys import RecommendationService
    from services.users import UserService
    from services.utils import normalize_analysis_text

    recsys = RecommendationService()
    assert (
        recsys.positive_top_k,
        recsys.negative_top_k,
        recsys.negative_penalty_weight,
        recsys.similarity_threshold,
    ) == (3, 2, 1.0, 0.5)
    assert config.vector_store.embeddings.model == "BAAI/bge-m3"
    assert config.vector_store.embeddings.revision and config.models.local_files_only
    events = json.loads(args.events.read_text())
    if not events or any(e["reaction"] not in {"like", "dislike"} for e in events):
        raise ValueError("Nonempty confirmed like/dislike events required")
    event_ids = {e["id"] for e in events}
    if any(seed_id not in event_ids for seed_id, _ in args.exclude_pair):
        raise ValueError("Excluded pair must refer to an audited seed")
    profiles: dict[int, tuple[list[list[float]], list[list[float]]]] = {}
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for uid in {e["user_id"] for e in events}:
            raw = db.execute(
                "SELECT cached_preferences, cached_avoidances FROM users WHERE user_id=?", (uid,)
            ).fetchone()
            if raw is None:
                raise ValueError("Event user missing")
            parsed = []
            for value in raw:
                vectors, dropped = UserService._sanitize_vectors(
                    json.loads(value or "[]"), config.vector_store.embeddings.dimension
                )
                if dropped or not np.isfinite(vectors).all():
                    raise ValueError("Invalid cached profile; refusing to silently alter it")
                parsed.append(vectors)
            profiles[uid] = (parsed[0], parsed[1])
    profile_digest = hashlib.sha256(json.dumps(profiles, sort_keys=True).encode()).hexdigest()
    rows = read_messages(args.database)
    by_id = {r["id"]: r for r in rows}
    if any(duplicate_id not in by_id for _, duplicate_id in args.exclude_pair):
        raise ValueError("Excluded duplicate message missing")
    by_embedding = {"msg_" + r["content_hash"][:16]: r for r in rows}
    for row in rows:
        row["clean"] = normalize_analysis_text(row["content"])
    links = [
        ("msg_" + r["content_hash"][:16], extra["duplicate_of"])
        for r in rows
        if (extra := json.loads(r["extra_data"] or "{}")).get("duplicate_of")
    ]
    report: dict[str, Any] = {
        "kind": "controlled marginal influence, not historical replay",
        "started_utc": datetime.now(UTC).isoformat(),
        "model": config.vector_store.embeddings.model,
        "revision": config.vector_store.embeddings.revision,
        "collection": config.vector_store.collection_name,
        "parameters": {
            "positive_top_k": recsys.positive_top_k,
            "negative_top_k": recsys.negative_top_k,
            "negative_penalty_weight": recsys.negative_penalty_weight,
            "similarity_threshold": recsys.similarity_threshold,
        },
        "profile_fingerprint": profile_digest,
        "manual_duplicate_pairs": args.exclude_pair,
        "events": [],
    }
    with tempfile.TemporaryDirectory(prefix="preference-influence-") as tmp:
        target = Path(tmp) / "chroma"
        report["source_fingerprint"] = snapshot(
            Path(config.vector_store.persist_dir).resolve(), target
        )
        collection = PersistentClient(
            path=str(target), settings=Settings(anonymized_telemetry=False)
        ).get_collection(config.vector_store.collection_name)
        store = VectorStore()
        store._collection = collection
        corpus_ids = collection.get(include=[])["ids"]
        embeddings = store.get_embeddings_by_ids(corpus_ids)
        if set(embeddings) != set(corpus_ids) or not set(corpus_ids) <= by_embedding.keys():
            raise ValueError("Incomplete corpus embeddings/message mapping")
        if not corpus_ids:
            raise ValueError("Empty corpus")
        report["corpus_count"] = len(corpus_ids)
        for event in events:
            seed = by_id[event["id"]]
            generated = vectorizer.get_embedding(seed["clean"], normalize=True)
            generated = generated / np.linalg.norm(generated)
            positive, negative = profiles[event["user_id"]]
            selected = positive if event["reaction"] == "like" else negative
            without, index, distance = remove_event(selected, generated.tolist())
            before_positive = without if event["reaction"] == "like" else positive
            before_negative = without if event["reaction"] == "dislike" else negative
            excluded = {eid for eid, row in by_embedding.items() if row["clean"] == seed["clean"]}
            for seed_id, duplicate_id in args.exclude_pair:
                if seed_id == seed["id"]:
                    excluded.add("msg_" + by_id[duplicate_id]["content_hash"][:16])
            excluded = duplicate_closure(excluded, links)
            scores = []
            for eid in sorted(corpus_ids):
                if eid in excluded:
                    continue
                row = by_embedding[eid]
                vector = np.asarray(embeddings[eid], dtype=np.float32)
                if (
                    vector.shape != (config.vector_store.embeddings.dimension,)
                    or not np.isfinite(vector).all()
                ):
                    raise ValueError("Invalid corpus vector")
                before = recsys.compute_interest_score(vector, before_positive, before_negative)
                after = recsys.compute_interest_score(vector, positive, negative)
                delta = {
                    name: getattr(after, name) - getattr(before, name)
                    for name in ("final", "positive", "negative")
                }
                assert abs(delta["negative" if event["reaction"] == "like" else "positive"]) < 1e-7
                similarities = (
                    recsys._compute_similarities(vector, without) if without else np.array([])
                )
                k = recsys.positive_top_k if event["reaction"] == "like" else recsys.negative_top_k
                cutoff = float(np.sort(similarities)[-min(k, len(without))]) if without else None
                event_similarity = float(
                    np.dot(vector, np.asarray(selected[index], dtype=np.float32))
                )
                scores.append(
                    {
                        "id": row["id"],
                        "source": row["source"],
                        "text": row["clean"],
                        "before": asdict(before),
                        "after": asdict(after),
                        "delta": delta,
                        "event_similarity": event_similarity,
                        "before_top_k_cutoff": cutoff,
                    }
                )
            scores.sort(key=lambda r: (-abs(r["delta"]["final"]), r["id"]))
            directional = sorted(
                scores,
                key=lambda r: (
                    (-1 if event["reaction"] == "like" else 1) * r["delta"]["final"],
                    r["id"],
                ),
            )[:15]
            entry = {
                "id": seed["id"],
                "reaction": event["reaction"],
                "evidence": event.get("evidence"),
                "text": seed["clean"],
                "profile_counts_after": {"positive": len(positive), "negative": len(negative)},
                "matched_index": index,
                "matched_l2": distance,
                "excluded_ids": sorted(
                    by_embedding[eid]["id"] for eid in excluded if eid in by_embedding
                ),
                "candidate_count": len(scores),
                "max_abs_delta": abs(scores[0]["delta"]["final"]),
                "affected": {
                    str(t): sum(abs(r["delta"]["final"]) >= t for r in scores)
                    for t in (0.05, 0.10, 0.20)
                },
                "crossings": {
                    str(t): crossings(scores, t) for t in (0.0, recsys.similarity_threshold)
                },
                "top_directional_ids": [r["id"] for r in directional],
                "scores": scores,
            }
            report["events"].append(entry)
            print(
                f"Completed {seed['id']}: match L2={distance:.3g}, max delta={entry['max_abs_delta']:.4f}, affected={entry['affected']}",
                flush=True,
            )
        assert collection.count() == len(corpus_ids)
    assert (
        hashlib.sha256(json.dumps(profiles, sort_keys=True).encode()).hexdigest() == profile_digest
    )
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# Marginal feedback influence",
        "",
        report["kind"],
        "",
        f"Corpus: {report['corpus_count']}; parameters: {report['parameters']}",
        "",
        "Full component scores/crossing IDs: results.json. Labels require manual review.",
    ]
    for e in report["events"]:
        lines += [
            "",
            f"## {e['id']} {e['reaction']}",
            "",
            excerpt(e["text"], 700),
            "",
            f"Candidates: {e['candidate_count']}; affected: {e['affected']}; max delta: {e['max_abs_delta']:.4f}",
            f"Crossings: {e['crossings']}",
            "",
            "| ID | Source | Before | After | Delta | Text |",
            "|---|---|---|---|---|---|",
        ]
        for r in e["scores"][:15]:
            lines.append(
                f"| {r['id']} | {excerpt(r['source'])} | {r['before']['final']:.4f} | {r['after']['final']:.4f} | {r['delta']['final']:+.4f} | {excerpt(r['text'], 420)} |"
            )
        lines += ["", "Directional top15 IDs: " + str(e["top_directional_ids"])]
    (args.output / "influence.md").write_text("\n".join(lines) + "\n")


def self_check() -> None:
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    without, index, distance = remove_event(vectors, [1.0, 0.0])
    assert without == [[0.0, 1.0]] and index == 0 and distance == 0
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    for invalid in ([[0.5, 0.5]], [[1.0, 0.0], [1.0, 0.0]]):
        try:
            remove_event(invalid, [1.0, 0.0])
        except ValueError:
            pass
        else:
            raise AssertionError("Unverified/ambiguous vector accepted")
    rows = [
        {"id": 1, "before": {"final": 0.49}, "after": {"final": 0.5}},
        {"id": 2, "before": {"final": 0.5}, "after": {"final": 0.4}},
    ]
    assert crossings(rows, 0.5) == {"up": [1], "down": [2]}
    from services.recsys import RecommendationService

    recsys = RecommendationService(positive_top_k=3, negative_top_k=2, negative_penalty_weight=1.0)
    candidate = np.array([1.0, 0.0], dtype=np.float32)
    positive = [[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]]
    negative = [[0.6, 0.8], [0.0, 1.0], [-1.0, 0.0]]
    after = recsys.compute_interest_score(candidate, positive, negative)
    before_like = recsys.compute_interest_score(candidate, positive[1:], negative)
    before_dislike = recsys.compute_interest_score(candidate, positive, negative[1:])
    assert np.isclose(after.final - before_like.final, 1 / 3)
    assert after.negative == before_like.negative
    assert np.isclose(after.final - before_dislike.final, -0.3)
    assert after.positive == before_dislike.positive
    print("Self-check passed")


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--database", type=Path, default=Path("news_aggregator.db"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--exclude-pair",
        type=int,
        nargs=2,
        action="append",
        default=[],
        metavar=("SEED", "DUPLICATE"),
    )
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif not args.events or not args.output:
        parser.error("--events and --output required")
    else:
        run(args)


if __name__ == "__main__":
    main()
