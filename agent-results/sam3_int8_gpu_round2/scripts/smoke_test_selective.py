# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Smoke test for the selective W8A8 PTQ SAM3 model (text + canvas modes).

Loads the assembled full model (selective PTQ vision-encoder + FP16 other
sub-models) on GPU and runs one inference in CLASSIC (text) and CANVAS modes
to confirm it loads and produces non-empty predictions.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("smoke")

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "agent-results/sam3_int8_gpu_round2/openvino-int8_ptq_gpu_selective"
IMAGE = ROOT / "library/examples/assets/coco/000000286874.jpg"
MASK = ROOT / "library/examples/assets/coco/000000286874_mask.png"
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "GPU"


def _count(result: list) -> int:
    """Count predicted instances in the first image's result dict."""
    if not result:
        return 0
    d = result[0]
    masks = d.get("pred_masks")
    if masks is None:
        return 0
    return int(masks.shape[0]) if hasattr(masks, "shape") else len(masks)


def main() -> int:
    from instantlearn.data import Sample
    from instantlearn.models.sam3 import SAM3OpenVINO
    from instantlearn.models.sam3.sam3 import Sam3PromptMode

    logger.info("Model dir: %s", MODEL_DIR)
    logger.info("Device: %s", DEVICE)
    logger.info("Image: %s", IMAGE)

    ok = True
    for mode in (Sam3PromptMode.CLASSIC, Sam3PromptMode.CANVAS):
        logger.info("=== mode=%s ===", mode.value)
        t0 = time.perf_counter()
        model = SAM3OpenVINO(
            model_dir=str(MODEL_DIR),
            device=DEVICE,
            prompt_mode=mode,
        )
        logger.info("loaded in %.2fs", time.perf_counter() - t0)

        if mode == Sam3PromptMode.CANVAS:
            # Canvas needs a reference image + bbox (derived from the mask).
            import numpy as np
            from instantlearn.data.utils.image import read_mask

            mask = np.asarray(read_mask(str(MASK)))
            mask = np.squeeze(mask)
            ys, xs = np.where(mask > 0)
            bbox = np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], dtype=np.float32)
            reference = Sample(
                image_path=str(IMAGE),
                masks=(mask > 0).astype(np.uint8)[None],
                bboxes=bbox,
                categories=["elephant"],
                category_ids=[0],
                is_reference=[True],
            )
        else:
            reference = Sample(categories=["elephant"], category_ids=[0])
        model.fit(reference)

        t1 = time.perf_counter()
        result = model.predict(
            Sample(image_path=str(IMAGE), categories=["elephant"]),
        )
        infer_s = time.perf_counter() - t1
        n = _count(result)
        logger.info("mode=%s: %d predictions in %.3fs", mode.value, n, infer_s)
        if n == 0:
            logger.warning("mode=%s produced 0 predictions", mode.value)
            ok = False

    logger.info("SMOKE TEST %s", "PASSED" if ok else "PRODUCED EMPTY (check)")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
