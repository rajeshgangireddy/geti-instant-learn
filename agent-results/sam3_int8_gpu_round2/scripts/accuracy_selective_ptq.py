# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fresh accuracy harness for SAM3 OpenVINO variants (text + canvas modes).

Evaluates a SAM3 OpenVINO model on COCO-format geti_datasets and reports
per-(variant, mode, dataset) instance-level F1 / IoU, matching the column
layout of ``library/tools/OpenVINO_SAM3_extended.csv`` so results are directly
comparable.

Metric (instance-level, INSTANCE annotation mode):
    * Greedy-match predicted instance masks to GT instance masks by IoU.
    * A match with IoU >= ``iou_thr`` (default 0.5) is a true positive (TP).
    * precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R).
    * per-image mean_iou = mean IoU over TP matches (0 if none).
    * Reported numbers are averaged over target images per dataset.

This is a *fresh* harness — numbers are not guaranteed bit-identical to the
historical CSV (which used a private script), but use the same datasets,
1-shot split, prompt modes, and an equivalent greedy-IoU F1 definition.

Examples:
    python accuracy_selective_ptq.py \
        --variants fp16 selective --modes text canvas \
        --datasets Candies Potatoes Nuts LED --device GPU
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("accuracy")

ROOT = Path(__file__).resolve().parents[3]
SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--rajeshgangireddy--SAM3_OpenVINO"
    / "snapshots/844e4143273676daa3402f69c866f8a71f65067f"
)
DATASET_ROOT = Path("/home/rgangire/workspace/data/prompt/geti_datasets/COCO")

VARIANT_DIRS = {
    "fp16": SNAP / "openvino-fp16",
    "selective": ROOT / "agent-results/sam3_int8_gpu_round2/openvino-int8_ptq_gpu_selective",
}
OUT_CSV = ROOT / "agent-results/sam3_int8_gpu_round2/accuracy_selective_vs_fp16.csv"


def _to_numpy_mask(mask: torch.Tensor | np.ndarray, h: int, w: int) -> np.ndarray:
    """Binarize and resize a mask to (h, w) as bool."""
    arr = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    arr = np.squeeze(arr)
    arr = arr > 0.5
    if arr.shape != (h, w):
        # Nearest-neighbour resize via torch for correctness.
        t = torch.from_numpy(arr.astype(np.uint8))[None, None].float()
        t = torch.nn.functional.interpolate(t, size=(h, w), mode="nearest")
        arr = t[0, 0].numpy() > 0.5
    return arr


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two binary masks."""
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def _instance_f1(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
    iou_thr: float,
) -> tuple[float, float, int]:
    """Greedy-match predictions to GT by IoU; return (f1, mean_tp_iou, n_pred)."""
    n_pred, n_gt = len(pred_masks), len(gt_masks)
    if n_pred == 0 and n_gt == 0:
        return 1.0, 1.0, 0
    if n_pred == 0 or n_gt == 0:
        return 0.0, 0.0, n_pred

    # IoU matrix.
    iou_mat = np.zeros((n_pred, n_gt), dtype=np.float32)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            iou_mat[i, j] = _iou(pm, gm)

    matched_gt: set[int] = set()
    matched_iou: list[float] = []
    # Greedy: highest IoU pairs first.
    pairs = sorted(
        ((iou_mat[i, j], i, j) for i in range(n_pred) for j in range(n_gt)),
        reverse=True,
    )
    used_pred: set[int] = set()
    for iou_val, i, j in pairs:
        if iou_val < iou_thr:
            break
        if i in used_pred or j in matched_gt:
            continue
        used_pred.add(i)
        matched_gt.add(j)
        matched_iou.append(iou_val)

    tp = len(matched_iou)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mean_iou = float(np.mean(matched_iou)) if matched_iou else 0.0
    return f1, mean_iou, n_pred


def _bbox_from_mask(mask: np.ndarray) -> list[float]:
    """Axis-aligned bbox [x1,y1,x2,y2] from a binary mask."""
    ys, xs = np.where(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def evaluate(  # noqa: C901, PLR0915
    variant: str,
    mode: str,
    dataset_name: str,
    device: str,
    iou_thr: float,
    max_images: int | None,
) -> dict | None:
    """Evaluate one (variant, mode, dataset) combination."""
    from instantlearn.data import Sample
    from instantlearn.data.coco import COCODataset
    from instantlearn.data.lvis import LVISAnnotationMode
    from instantlearn.models.sam3 import SAM3OpenVINO
    from instantlearn.models.sam3.sam3 import Sam3PromptMode

    model_dir = VARIANT_DIRS[variant]
    prompt_mode = {"text": Sam3PromptMode.CLASSIC, "canvas": Sam3PromptMode.CANVAS}[mode]

    ds = COCODataset(
        root=DATASET_ROOT / dataset_name,
        n_shots=1,
        annotation_mode=LVISAnnotationMode.INSTANCE,
    )
    ref_ds = ds.get_reference_dataset()
    tgt_ds = ds.get_target_dataset()
    if len(tgt_ds) == 0:
        logger.warning("%s: no target images, skipping", dataset_name)
        return None

    # Clear GPU kernel cache to avoid stale-INT8-cache inconsistency (observed).
    cache = Path(model_dir) / ".ov_cache"
    if cache.exists():
        import shutil

        shutil.rmtree(cache)

    t_load = time.perf_counter()
    model = SAM3OpenVINO(model_dir=str(model_dir), device=device, prompt_mode=prompt_mode)
    load_time = time.perf_counter() - t_load

    # Fit.
    ref_samples = [ref_ds[i] for i in range(len(ref_ds))]
    if mode == "canvas":
        model.fit(ref_samples)
    else:
        # Classic: build category mapping from all dataset categories.
        cats = ds.categories
        model.fit(Sample(categories=cats, category_ids=list(range(len(cats)))))

    latencies: list[float] = []
    f1s: list[float] = []
    ious: list[float] = []
    npreds: list[int] = []

    n_eval = len(tgt_ds) if max_images is None else min(max_images, len(tgt_ds))
    for idx in range(n_eval):
        sample = tgt_ds[idx]
        h, w = sample.image.shape[-2:]
        gt = [_to_numpy_mask(m, h, w) for m in sample.masks] if sample.masks is not None else []

        t0 = time.perf_counter()
        result = model.predict(
            Sample(image=sample.image, image_path=sample.image_path, categories=ds.categories),
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pred = result[0] if result else {}
        pm = pred.get("pred_masks")
        pred_masks = [_to_numpy_mask(pm[k], h, w) for k in range(len(pm))] if pm is not None and len(pm) else []

        f1, miou, npred = _instance_f1(pred_masks, gt, iou_thr)
        f1s.append(f1)
        ious.append(miou)
        npreds.append(npred)

    row = {
        "platform": "Arc_B60",
        "backend": "openvino",
        "variant": "int8_ptq_selective" if variant == "selective" else variant,
        "device": device,
        "mode": mode,
        "dataset": dataset_name,
        "n_images": n_eval,
        "mean_latency_ms": float(np.mean(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "fps": 1000.0 / float(np.mean(latencies)) if latencies else 0.0,
        "mean_f1": float(np.mean(f1s)),
        "mean_iou": float(np.mean(ious)),
        "avg_predictions": float(np.mean(npreds)),
        "load_time_s": load_time,
    }
    logger.info(
        "%s | %s | %s: F1=%.4f IoU=%.4f preds=%.1f lat=%.1fms (n=%d)",
        variant,
        mode,
        dataset_name,
        row["mean_f1"],
        row["mean_iou"],
        row["avg_predictions"],
        row["mean_latency_ms"],
        n_eval,
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["fp16", "selective"])
    parser.add_argument("--modes", nargs="+", default=["text", "canvas"])
    parser.add_argument("--datasets", nargs="+", default=["Candies", "Potatoes", "Nuts", "LED"])
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    rows: list[dict] = []
    for variant in args.variants:
        for mode in args.modes:
            for dataset_name in args.datasets:
                try:
                    row = evaluate(
                        variant, mode, dataset_name, args.device, args.iou_thr, args.max_images
                    )
                except Exception:
                    logger.exception("FAILED: %s/%s/%s", variant, mode, dataset_name)
                    continue
                if row:
                    rows.append(row)

    if rows:
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with OUT_CSV.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Wrote %d rows to %s", len(rows), OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
