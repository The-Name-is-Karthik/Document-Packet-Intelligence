from __future__ import annotations

from typing import Any, Iterator

from datasets import load_dataset


def iter_doc_split_benchmark(
    subset: str = "our200",
    split: str = "test",
    wanted_ids: set[str] | None = None,
    *,
    with_images: bool = True,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Yield one stream at a time from nutrientdocs/doc-split-benchmark.

    Columns: stream_id, position, boundary, page_text, image, source.
    Option A: decode images only for the current stream, then caller drops them.
    """
    ds = load_dataset("nutrientdocs/doc-split-benchmark", subset, split=split)
    if wanted_ids is not None:
        keep = frozenset(wanted_ids)
        ds = ds.filter(lambda sid: str(sid) in keep, input_columns=["stream_id"])
    if not with_images and "image" in ds.column_names:
        ds = ds.remove_columns(["image"])

    buf: list[dict[str, Any]] = []
    cur: str | None = None
    for row in ds:
        sid = str(row["stream_id"])
        if cur is not None and sid != cur:
            yield cur, _finalize(buf)
            buf = []
        cur = sid
        page: dict[str, Any] = {
            "stream_id": sid,
            "position": int(row["position"]),
            "text": row.get("page_text") or "",
            "label": int(row.get("boundary", 0)),
            "is_boundary": int(row.get("boundary", 0)),
            "source": row.get("source") or "",
            "image": row.get("image") if with_images else None,
        }
        buf.append(page)
    if buf and cur is not None:
        yield cur, _finalize(buf)


def _finalize(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pages.sort(key=lambda p: p["position"])
    if pages:
        pages[0]["label"] = 1
        pages[0]["is_boundary"] = 1
    # Benchmark positions are often 0-based; Stage1 uses absolute positions as page ids.
    # Keep original position values (0-based is fine for metrics as long as consistent).
    return pages


def list_stream_ids(subset: str = "our200", split: str = "test") -> list[str]:
    ds = load_dataset("nutrientdocs/doc-split-benchmark", subset, split=split)
    if "image" in ds.column_names:
        ds = ds.remove_columns(["image"])
    return sorted({str(r["stream_id"]) for r in ds})
