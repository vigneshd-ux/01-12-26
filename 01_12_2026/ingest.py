from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document

TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SUPPORTED = {".pdf", ".docx", ".csv"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(relative_path: str, locator: str, ordinal: int) -> str:
    identity = f"{relative_path}\0{locator}\0{ordinal}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def split_text(text: str, size: int) -> list[str]:
    matches = list(TOKEN.finditer(text))
    return [text[matches[i].start():matches[min(i + size, len(matches)) - 1].end()]
            for i in range(0, len(matches), size)]


def extract_units(path: Path) -> list[tuple[str, str]]:
    """Return (locator, text) units; CSV records stay row-aligned."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pdf = pymupdf.open(path)
        try:
            units = []
            for page_no, page in enumerate(pdf, 1):
                text = page.get_text("text")
                # The generated corpus has a page title outside the body text.
                lines = text.splitlines()
                if lines and lines[0].startswith("YOHO ") and " | Page " in lines[0]:
                    text = "\n".join(lines[1:])
                units.append((f"page:{page_no}", text))
            return units
        finally:
            pdf.close()
    if suffix == ".docx":
        doc = Document(path)
        return [(f"section:{n}", para.text) for n, para in enumerate(
            (p for p in doc.paragraphs if p.text.strip() and not p.style.name.startswith(("Heading", "Title"))), 1)]
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            units = []
            for row_no, row in enumerate(reader, 2):
                # Preserve every column and its header so each row is independently searchable.
                text = "\n".join(f"{key}: {value}" for key, value in row.items())
                units.append((f"row:{row_no}", text))
            return units
    raise ValueError(f"Unsupported format: {path.suffix}")


def index_file(path: Path, root: Path, digest: str, chunk_size: int) -> list[dict[str, Any]]:
    relative = path.relative_to(root).as_posix()
    chunks = []
    for locator, text in extract_units(path):
        # Row-per-chunk keeps CSV fields together. Narrative units are token-windowed.
        parts = [text] if path.suffix.lower() == ".csv" else split_text(text, chunk_size)
        for part_no, content in enumerate(parts, 1):
            if not content.strip():
                continue
            chunk_id = stable_id(relative, locator, part_no)
            chunks.append({
                "chunk_id": chunk_id,
                "text": content,
                "file_hash": digest,
                "metadata": {
                    "source": relative,
                    "filename": path.name,
                    "file_type": path.suffix.lower().lstrip("."),
                    "locator": locator,
                    "chunk_index": part_no,
                    "chunk_size": chunk_size,
                    "row_based": path.suffix.lower() == ".csv",
                },
            })
    return chunks


def write_jsonl(path: Path, chunks: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def ingest(root: Path, output: Path, state_path: Path, chunk_size: int = 128) -> dict[str, Any]:
    started = time.perf_counter()
    root = root.resolve()
    state: dict[str, Any] = {"files": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    previous = state.get("files", {})
    current: dict[str, Any] = {}
    unchanged = 0
    reindexed = 0
    skipped: list[str] = []
    files = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED),
                   key=lambda p: p.relative_to(root).as_posix())
    for path in files:
        rel = path.relative_to(root).as_posix()
        digest = file_hash(path)
        saved = previous.get(rel)
        if saved and saved.get("file_hash") == digest:
            current[rel] = saved
            unchanged += 1
            continue
        try:
            chunks = index_file(path, root, digest, chunk_size)
        except Exception as exc:
            skipped.append(f"{rel}: {type(exc).__name__}: {exc}")
            continue
        current[rel] = {"file_hash": digest, "chunks": chunks}
        reindexed += 1
    all_chunks = [chunk for rel in sorted(current) for chunk in current[rel]["chunks"]]
    write_jsonl(output, all_chunks)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    state_tmp.write_text(json.dumps({"files": current}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    state_tmp.replace(state_path)
    summary = {
        "files": len(files), "chunks": len(all_chunks), "unchanged": unchanged,
        "reindexed": reindexed, "skipped": skipped, "elapsed_seconds": time.perf_counter() - started,
    }
    print(f"Files: {summary['files']} | Chunks: {summary['chunks']} | "
          f"Unchanged: {unchanged} | Re-indexed: {reindexed} | "
          f"Time: {summary['elapsed_seconds']:.3f}s | Skipped files: {len(skipped)}")
    for item in skipped:
        print(f"  Skipped: {item}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("index/chunks.jsonl"))
    parser.add_argument("--state", type=Path, default=Path("index/ingestion_state.json"))
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    ingest(args.data, args.output, args.state, args.chunk_size)


if __name__ == "__main__":
    main()
