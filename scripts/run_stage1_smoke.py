#!/usr/bin/env python3
"""Option A smoke: stream HF images, encode, drop pixels, train + assignment metrics."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import boundary_metrics  # noqa: E402
from src.ingestion.openpss import collect_pairs, iter_hf_streams, json_stream_ids  # noqa: E402
from src.stage1.crf_smoother import decode_boundaries  # noqa: E402
from src.stage1.fast_screening import FastScreeningClassifier  # noqa: E402
from src.stage1.pipeline import Stage1Pipeline  # noqa: E402
from src.utils.config import ROOT as PROJECT_ROOT  # noqa: E402
from src.utils.config import get_device  # noqa: E402


def _rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if rss > 10_000_000:
        return round(rss / (1024 * 1024), 1)
    return round(rss / 1024, 1)


def _encode_split(
    clf: FastScreeningClassifier,
    regime: str,
    split: str,
    max_streams: int,
    max_pages: int = 0,
    wanted_ids: set[str] | None = None,
):
    wanted = wanted_ids if wanted_ids is not None else set(json_stream_ids(regime, split, max_streams))
    pairs = []
    n_pages = 0
    n_streams = 0
    t0 = time.perf_counter()
    for _sid, pages in iter_hf_streams(regime, split, wanted_ids=wanted):
        if max_pages > 0:
            pages = pages[:max_pages]
        clf.extractor.precompute(pages)
        n_pages += len(pages)
        n_streams += 1
        pairs.extend(collect_pairs({_sid: pages}))
        if n_streams % 10 == 0 or n_streams == len(wanted):
            print(f"  encoded {regime} {split} {n_streams}/{len(wanted)} pages={len(pages)} rss={_rss_mb()}MB")
    return pairs, n_pages, n_streams, time.perf_counter() - t0


def _collect_probs(
    pipe: Stage1Pipeline,
    regime: str,
    split: str,
    wanted: set[str],
):
    records = []
    latencies = []
    t0 = time.perf_counter()
    for sid, pages in iter_hf_streams(regime, split, wanted_ids=wanted):
        res = pipe.process_stream(pages)
        y_true = [int(p.get("label", 0)) for p in pages]
        if y_true:
            y_true[0] = 1
        records.append(
            {
                "stream_id": sid,
                "y_true": y_true,
                "probs": res["probs"],
                "documents": res["documents"][:3],
            }
        )
        latencies.append(res["latency_ms_per_pair"])
        if len(records) % 10 == 0 or len(records) == len(wanted):
            print(f"  probs {regime} {split} {len(records)}/{len(wanted)} pages={len(pages)} rss={_rss_mb()}MB")
    return records, latencies, time.perf_counter() - t0


def _score_records(records, threshold: float, stay: float, orphan: float) -> dict:
    all_true: list[int] = []
    all_pred: list[int] = []
    for rec in records:
        pred = decode_boundaries(rec["probs"], threshold=threshold, stay=stay, orphan_threshold=orphan)
        all_true.extend(rec["y_true"])
        all_pred.extend(pred)
    metrics = boundary_metrics(all_true, all_pred)
    metrics.update({"threshold": threshold, "viterbi_stay": stay})
    return metrics


def main() -> None:
    short_max = int(os.environ.get("STAGE1_SHORT_MAX_STREAMS", os.environ.get("STAGE1_MAX_STREAMS", "50")))
    long_max = int(os.environ.get("STAGE1_LONG_MAX_STREAMS", "50"))
    long_max_pages = int(os.environ.get("STAGE1_LONG_MAX_PAGES", "80"))
    val_frac = float(os.environ.get("STAGE1_VAL_FRAC", "0.2"))
    device = get_device()

    short_all = json_stream_ids("SHORT", "train", short_max)
    n_val = max(1, int(len(short_all) * val_frac)) if len(short_all) > 5 else 0
    val_ids = set(short_all[-n_val:]) if n_val else set()
    train_short_ids = set(short_all[:-n_val]) if n_val else set(short_all)
    long_ids = set(json_stream_ids("LONG", "train", long_max))

    print(
        f"Exp D full-SHORT+capped-LONG  device={device}  "
        f"short_train={len(train_short_ids)} short_val={len(val_ids)} "
        f"long={len(long_ids)} cap={long_max_pages}"
    )

    t_all = time.perf_counter()
    clf = FastScreeningClassifier()
    train_pairs: list = []
    per_regime = {}

    pairs, pages, streams, elapsed = _encode_split(
        clf, "SHORT", "train", 0, wanted_ids=train_short_ids
    )
    train_pairs.extend(pairs)
    per_regime["SHORT"] = {
        "n_streams": streams,
        "n_pages": pages,
        "n_pairs": len(pairs),
        "encode_s": round(elapsed, 2),
        "max_pages": None,
    }
    print(f"Train SHORT: {pages} pages, {len(pairs)} pairs in {elapsed:.1f}s")

    pairs_l, pages_l, streams_l, elapsed_l = _encode_split(
        clf, "LONG", "train", 0, max_pages=long_max_pages, wanted_ids=long_ids
    )
    train_pairs.extend(pairs_l)
    per_regime["LONG"] = {
        "n_streams": streams_l,
        "n_pages": pages_l,
        "n_pairs": len(pairs_l),
        "encode_s": round(elapsed_l, 2),
        "max_pages": long_max_pages,
    }
    print(f"Train LONG: {pages_l} pages, {len(pairs_l)} pairs in {elapsed_l:.1f}s")
    encode_s = elapsed + elapsed_l
    print(f"Train encode total: {pages + pages_l} pages, {len(train_pairs)} pairs in {encode_s:.1f}s")

    t_fit = time.perf_counter()
    clf.fit(train_pairs, precomputed=True)
    fit_s = time.perf_counter() - t_fit
    model_path = clf.model_path
    model_mb = round(model_path.stat().st_size / (1024 * 1024), 3)
    print(f"HGB fit {fit_s:.1f}s  model={model_mb}MB -> {model_path}")

    pipe = Stage1Pipeline(regime="SHORT", classifier=clf)
    stay = pipe.cfg.stage1.viterbi_stay
    orphan = pipe.cfg.stage1.orphan_threshold

    val_records, _, val_s = _collect_probs(pipe, "SHORT", "train", val_ids)
    val_sweep = []
    best_val = None
    for thr in (0.50, 0.55, 0.62, 0.68, 0.74, 0.80, 0.85):
        m = _score_records(val_records, thr, stay, orphan)
        val_sweep.append(m)
        print(f"  VAL threshold={thr:.2f}  P={m['boundary_precision']} R={m['boundary_recall']} F1={m['boundary_f1']}")
        if best_val is None or m["boundary_f1"] > best_val["boundary_f1"]:
            best_val = m
    chosen = float(best_val["threshold"]) if best_val else 0.62
    print(f"Chosen threshold from VAL F1: {chosen}")

    test_ids = set(json_stream_ids("SHORT", "test", 0))
    test_records, latencies, eval_s = _collect_probs(pipe, "SHORT", "test", test_ids)
    test_at_val = _score_records(test_records, chosen, stay, orphan)
    test_at_062 = _score_records(test_records, 0.62, stay, orphan)
    print(
        f"TEST @val_thr={chosen} F1={test_at_val['boundary_f1']}  "
        f"TEST @0.62 F1={test_at_062['boundary_f1']}"
    )

    sample = {
        "stream_id": test_records[0]["stream_id"] if test_records else None,
        "documents": test_records[0]["documents"] if test_records else [],
        "n_pages": len(test_records[0]["y_true"]) if test_records else 0,
    }
    sample_path = PROJECT_ROOT / "benchmarks" / "samples" / "stage1_packet.json"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_text(json.dumps(sample, indent=2))

    report = {
        "stage": 1,
        "subset": "exp_d_full_short_capped_long",
        "threshold_selected_on": "SHORT train val (last 20% stream ids)",
        "chosen_threshold": chosen,
        "data_source": "nutrientdocs/openpss-mirror",
        "device": device,
        "train": {
            "n_pairs": len(train_pairs),
            "encode_s": round(encode_s, 2),
            "fit_s": round(fit_s, 2),
            "by_regime": per_regime,
            "short_val_streams": len(val_ids),
        },
        "val_sweep": val_sweep,
        "val_best": best_val,
        "val_elapsed_s": round(val_s, 2),
        "test_at_val_threshold": test_at_val,
        "test_at_0.62": test_at_062,
        "boundary_precision": test_at_val["boundary_precision"],
        "boundary_recall": test_at_val["boundary_recall"],
        "boundary_f1": test_at_val["boundary_f1"],
        "page_grouping_accuracy": test_at_val["page_grouping_accuracy"],
        "page_grouping_ari": test_at_val["page_grouping_ari"],
        "classification_accuracy": None,
        "inference_latency_ms_per_pair": round(sum(latencies) / max(1, len(latencies)), 2),
        "memory_rss_mb_peak": _rss_mb(),
        "model_size_mb": model_mb,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "counts": {"tp": test_at_val["tp"], "fp": test_at_val["fp"], "fn": test_at_val["fn"]},
        "eval": {
            "n_streams": len(test_records),
            "n_pages": sum(len(r["y_true"]) for r in test_records),
            "elapsed_s": round(eval_s, 2),
        },
        "sample_output": str(sample_path),
    }
    out = PROJECT_ROOT / "benchmarks" / "reports" / "stage1_full_short.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
