"""Compare feedback inputs against a disposable snapshot of the existing corpus.

Run from the repository root with uv run python -m scripts.audit_preference_scope.
Only report files and a temporary Chroma copy are written; never open live Chroma
with PersistentClient (even querying can write its internal state).
"""

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def clip_words(text: str, limit: int) -> str:
    """Keep a prefix ending at whitespace; never split a word."""
    if len(text) <= limit:
        return text
    prefix = text[:limit]
    if text[limit].isspace():
        return prefix.rstrip()
    return re.sub(r"\S+$", "", prefix).rstrip()


def variants(text: str) -> dict[str, str]:
    """A uses normalized text verbatim; paragraphs are blank-line-separated text blocks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if any(c.isalnum() for c in p)]
    if not paragraphs:
        raise ValueError("No substantive text")
    lead = paragraphs[0]
    body = "\n\n".join(paragraphs[1:])
    continuation = clip_words(body, max(0, 1200 - len(lead) - 2))
    return {
        "A": text,
        "B": "\n\n".join(paragraphs[:2]),
        "C": clip_words(text, 1000),
        "D": lead + ("\n\n" + continuation if continuation else ""),
    }


def fingerprint(root: Path) -> dict[str, str]:
    """Detect any persisted source change while copying; fail rather than mix states."""
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.name.endswith("-shm"):
            with path.open("rb") as stream:
                hashes[str(path.relative_to(root))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return hashes


def snapshot(source: Path, target: Path) -> dict[str, str]:
    """Read live SQLite via mode=ro and back up only into a disposable directory."""
    if not (source / "chroma.sqlite3").is_file():
        raise ValueError("Existing Chroma database required")
    before = fingerprint(source)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.sqlite3*"))
    with sqlite3.connect((source / "chroma.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        with sqlite3.connect(target / "chroma.sqlite3") as copy:
            db.backup(copy)
    if fingerprint(source) != before:
        raise RuntimeError("Corpus changed during snapshot; rerun during a quiet interval")
    return before


def read_messages(path: Path) -> list[dict[str, Any]]:
    """Read only public post fields, without users or profile vectors."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in db.execute(
                "SELECT m.id, m.content, m.content_hash, m.embedding_id, m.extra_data, "
                "COALESCE(s.username, s.title, 'unknown') AS source "
                "FROM messages m LEFT JOIN sources s ON s.id=m.source_fk"
            )
        ]


def duplicate_closure(initial: set[str], links: list[tuple[str, str]]) -> set[str]:
    """Exclude every linked copy regardless of row order, including ancestor copies."""
    graph: dict[str, set[str]] = {}
    for child, parent in links:
        graph.setdefault(child, set()).add(parent)
        graph.setdefault(parent, set()).add(child)
    excluded = set(initial)
    pending = list(initial)
    while pending:
        for neighbor in graph.get(pending.pop(), set()) - excluded:
            excluded.add(neighbor)
            pending.append(neighbor)
    return excluded


def excerpt(text: str, limit: int = 260) -> str:
    return clip_words(" ".join(text.split()), limit).replace("|", "\\|")


def run(args: argparse.Namespace) -> None:
    from chromadb import PersistentClient
    from chromadb.config import Settings

    from core.config import config
    from ml.vector_store import VectorStore
    from ml.vectorizer import vectorizer
    from services.utils import normalize_analysis_text

    if config.vector_store.embeddings.model != "BAAI/bge-m3":
        raise ValueError("This audit requires the current pinned BGE-M3")
    if not config.vector_store.embeddings.revision or not config.models.local_files_only:
        raise ValueError("Pinned offline model required")
    rows = read_messages(args.database)
    by_id = {row["id"]: row for row in rows}
    seeds = [by_id[mid] for mid in args.message_ids]
    manual_exclusions: dict[int, set[str]] = {}
    for seed_id, duplicate_id in args.exclude_pair:
        if seed_id not in args.message_ids:
            raise ValueError("Excluded pair must refer to a requested seed")
        manual_exclusions.setdefault(seed_id, set()).add(
            "msg_" + by_id[duplicate_id]["content_hash"][:16]
        )
    for row in rows:
        row["clean"] = normalize_analysis_text(row["content"])
        row["extra"] = json.loads(row["extra_data"] or "{}")
    by_embedding = {"msg_" + row["content_hash"][:16]: row for row in rows}
    report: dict[str, Any] = {
        "started_utc": datetime.now(UTC).isoformat(),
        "model": config.vector_store.embeddings.model,
        "revision": config.vector_store.embeddings.revision,
        "collection": config.vector_store.collection_name,
        "seeds": [],
        "manual_duplicate_pairs": args.exclude_pair,
    }
    with tempfile.TemporaryDirectory(prefix="preference-scope-") as tmp:
        target = Path(tmp) / "chroma"
        hashes = snapshot(Path(config.vector_store.persist_dir).resolve(), target)
        report["source_fingerprint"] = hashes
        client = PersistentClient(path=str(target), settings=Settings(anonymized_telemetry=False))
        collection = client.get_collection(config.vector_store.collection_name)
        if (collection.metadata or {}).get("hnsw:space") != "cosine":
            raise ValueError("Cosine corpus required")
        store = VectorStore()
        # Reuse search API, bypassing its get_or_create path entirely.
        store._collection = collection
        count = collection.count()
        report["corpus_count"] = count
        for seed in seeds:
            inputs = variants(seed["clean"])
            embeddings = vectorizer.get_embeddings(list(inputs.values()), batch_size=1)
            excluded = {"msg_" + seed["content_hash"][:16]}
            excluded.update(manual_exclusions.get(seed["id"], set()))
            excluded.update(
                "msg_" + row["content_hash"][:16] for row in rows if row["clean"] == seed["clean"]
            )
            excluded = duplicate_closure(
                excluded,
                [
                    ("msg_" + row["content_hash"][:16], row["extra"]["duplicate_of"])
                    for row in rows
                    if row["extra"].get("duplicate_of")
                ],
            )
            entry: dict[str, Any] = {
                "id": seed["id"],
                "source": seed["source"],
                "text": seed["clean"],
                "variants": {},
            }
            for (label, text), embedding in zip(inputs.items(), embeddings, strict=True):
                # Overfetch only replaces excluded seeds/duplicates; evaluated k stays 20.
                n = min(count, 40)
                while True:
                    found = store.search(embedding.tolist(), n_results=n)
                    if not found["ids"][0]:
                        raise RuntimeError("Empty/failed corpus query")
                    neighbors = []
                    removed = []
                    for eid, distance, document, metadata in zip(
                        found["ids"][0],
                        found["distances"][0],
                        found["documents"][0],
                        found["metadatas"][0],
                        strict=True,
                    ):
                        neighbor = by_embedding.get(eid)
                        clean = neighbor["clean"] if neighbor else normalize_analysis_text(document)
                        if (
                            eid in excluded
                            or clean == seed["clean"]
                            or ((metadata or {}).get("duplicate_of") in excluded - {None})
                        ):
                            removed.append(eid)
                            continue
                        neighbors.append(
                            {
                                "embedding_id": eid,
                                "id": neighbor["id"] if neighbor else None,
                                "similarity": 1.0 - distance,
                                "source": neighbor["source"]
                                if neighbor
                                else (metadata or {}).get("channel", "unknown"),
                                "text": clean,
                            }
                        )
                    if len(neighbors) >= 20 or n == count:
                        break
                    n = min(count, n * 2)
                entry["variants"][label] = {
                    "input": text,
                    "chars": len(text),
                    "excluded": removed,
                    "top20": neighbors[:20],
                }
            report["seeds"].append(entry)
            print(f"Completed seed {seed['id']}", flush=True)
        if collection.count() != count:
            raise RuntimeError("Disposable corpus count changed")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    lines = [
        "# Preference scope audit",
        "",
        f"Model: {report['model']} @ {report['revision']}",
        f"Corpus: {report['collection']}; {report['corpus_count']} messages.",
        "",
        "Similarity = 1 - cosine distance. Top20/full texts: results.json.",
        "Duplicates: source ID, normalized exact text and existing duplicate_of links.",
        "Human-reviewed semantic duplicates: " + str(args.exclude_pair),
        "Additional semantic paraphrases require human review (--exclude-pair SEED DUPLICATE).",
    ]
    for seed in report["seeds"]:
        lines += ["", f"## Seed {seed['id']} ({seed['source']})", "", excerpt(seed["text"], 500)]
        for label, result in seed["variants"].items():
            lines += [
                "",
                f"### {label}: {result['chars']} chars",
                "",
                excerpt(result["input"], 350),
                "",
                "| Rank | Similarity | ID | Source | Text |",
                "|---|---|---|---|---|",
            ]
            for rank, row in enumerate(result["top20"][:10], 1):
                lines.append(
                    f"| {rank} | {row['similarity']:.4f} | {row['id']} | {excerpt(row['source'])} | {excerpt(row['text'])} |"
                )
    (args.output / "neighbors.md").write_text("\n".join(lines) + "\n")


def self_check() -> None:
    assert duplicate_closure({"a"}, [("c", "b"), ("b", "a"), ("x", "y")]) == {"a", "b", "c"}
    assert duplicate_closure({"c"}, [("c", "b"), ("b", "a"), ("a", "c")]) == {"a", "b", "c"}
    assert clip_words("one two three", 6) == "one"
    assert clip_words("one two three", 7) == "one two"
    assert clip_words("longword", 3) == ""
    text = "!!!\n\nLead\n\nSecond paragraph\n\n" + "body " * 400
    result = variants(text)
    assert result["A"] == text
    assert result["B"] == "Lead\n\nSecond paragraph"
    assert len(result["C"]) <= 1000 and len(result["D"]) <= 1200
    assert variants("x" * 1300 + "\n\nbody")["D"] == "x" * 1300
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source"
        source.mkdir()
        with sqlite3.connect(source / "chroma.sqlite3") as db:
            db.execute("CREATE TABLE example (id INTEGER)")
        before = fingerprint(source)
        assert snapshot(source, Path(tmp) / "copy") == before
        assert fingerprint(source) == before
    print("Self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message-ids", type=int, nargs="+")
    parser.add_argument("--database", type=Path, default=Path("news_aggregator.db"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument(
        "--exclude-pair",
        type=int,
        nargs=2,
        action="append",
        default=[],
        metavar=("SEED", "DUPLICATE"),
        help="Human-confirmed semantic duplicate, repeatable",
    )
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif not args.message_ids or not args.output:
        parser.error("--message-ids and --output are required")
    else:
        run(args)


if __name__ == "__main__":
    main()
