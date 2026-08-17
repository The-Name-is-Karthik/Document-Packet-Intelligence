from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

from src.utils.config import ROOT


def json_stream_ids(regime: str, split: str, max_streams: int = 0) -> list[str]:
    path = ROOT / "data" / f"openpss_{regime.lower()}" / f"{split}.json"
    rows = json.loads(path.read_text())
    ids = sorted({str(r["stream_id"]) for r in rows})
    if max_streams > 0:
        ids = ids[:max_streams]
    return ids


def _finalize_stream(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pages.sort(key=lambda p: p["position"])
    if pages:
        pages[0]["label"] = 1
        pages[0]["is_boundary"] = 1
    return pages


def iter_hf_streams(
    regime: str,
    split: str,
    wanted_ids: set[str] | None = None,
):
    """Yield one stream at a time. Filter on stream_id first so skipped rows never decode images."""
    ds = load_dataset(
        "nutrientdocs/openpss-mirror",
        regime.upper(),
        split=split,
    )
    if wanted_ids is not None:
        keep = frozenset(wanted_ids)
        ds = ds.filter(
            lambda sid: str(sid) in keep,
            input_columns=["stream_id"],
        )
    buf: list[dict[str, Any]] = []
    cur: str | None = None
    for row in ds:
        sid = str(row["stream_id"])
        if cur is not None and sid != cur:
            yield cur, _finalize_stream(buf)
            buf = []
        cur = sid
        buf.append(
            {
                "stream_id": sid,
                "position": int(row["position"]),
                "text": row.get("text") or "",
                "label": int(row.get("label", 0)),
                "is_boundary": int(row.get("label", 0)),
                "image": row.get("image"),
            }
        )
    if buf and cur is not None:
        yield cur, _finalize_stream(buf)


def load_openpss(
    regime: str = "SHORT",
    split: str = "train",
    streaming: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Load openpss-mirror pages grouped by stream_id."""
    ds = load_dataset(
        "nutrientdocs/openpss-mirror",
        regime.upper(),
        split=split,
        streaming=streaming,
    )
    streams: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        sid = str(row["stream_id"])
        page = {
            "stream_id": sid,
            "position": int(row["position"]),
            "text": row.get("text") or "",
            "label": int(row.get("label", 0)),
            "is_boundary": int(row.get("label", 0)),
            "image": row.get("image"),
        }
        streams.setdefault(sid, []).append(page)
    for pages in streams.values():
        pages.sort(key=lambda p: p["position"])
        if pages:
            pages[0]["label"] = 1
            pages[0]["is_boundary"] = 1
    return streams


def save_openpss_slice(
    regime: str = "SHORT",
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Persist train/test JSON slices to data/openpss_{regime}/ (text only, no images)."""
    out = out_dir or ROOT / "data" / f"openpss_{regime.lower()}"
    out.mkdir(parents=True, exist_ok=True)
    keep = ("stream_id", "position", "text", "label")
    paths: list[Path] = []
    for split in ("train", "test"):
        ds = load_dataset(
            "nutrientdocs/openpss-mirror",
            regime.upper(),
            split=split,
        )
        drop = [c for c in ds.column_names if c not in keep]
        if drop:
            ds = ds.remove_columns(drop)
        path = out / f"{split}.json"
        n = 0
        with path.open("w", encoding="utf-8") as f:
            f.write("[\n")
            first = True
            for row in ds:
                rec = {
                    "stream_id": str(row["stream_id"]),
                    "position": int(row["position"]),
                    "text": row.get("text") or "",
                    "label": int(row.get("label", 0)),
                }
                if not first:
                    f.write(",\n")
                json.dump(rec, f, ensure_ascii=False)
                first = False
                n += 1
            f.write("\n]\n")
        print(f"  wrote {n} rows -> {path}")
        paths.append(path)
    return paths[0], paths[1]


def load_openpss_json(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    rows = json.loads(Path(path).read_text())
    streams: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        sid = str(row["stream_id"])
        page = {
            "stream_id": sid,
            "position": int(row["position"]),
            "text": row.get("text") or "",
            "label": int(row.get("label", 0)),
            "is_boundary": int(row.get("label", 0)),
            "image": None,
        }
        streams.setdefault(sid, []).append(page)
    for pages in streams.values():
        pages.sort(key=lambda p: p["position"])
        if pages:
            pages[0]["label"] = 1
            pages[0]["is_boundary"] = 1
    return streams


def collect_pairs(
    streams: dict[str, list[dict[str, Any]]],
) -> list[tuple[dict[str, Any], dict[str, Any], int]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pages in streams.values():
        for i in range(1, len(pages)):
            y = int(pages[i].get("label", pages[i].get("is_boundary", 0)))
            pairs.append((pages[i - 1], pages[i], y))
    return pairs
