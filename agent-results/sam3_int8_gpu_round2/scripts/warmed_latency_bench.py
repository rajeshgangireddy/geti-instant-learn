# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Warmed steady-state latency benchmark: FP16 vs selective W8A8 PTQ SAM3.

Two measurements, both warmed:

1. **Isolated vision-encoder** via OpenVINO ``benchmark_app``
   (``-hint latency -niter 200 -nireq 1 -api sync``, ``.ov_cache`` cleared first).
   This reproduces the OMEGA methodology that reported the -23.6% VE win.

2. **End-to-end pipeline** via ``SAM3OpenVINO.predict`` on one fixed image,
   ``--warmup`` discarded iterations then ``--iters`` timed iterations, median
   reported. The model is compiled once; ``.ov_cache`` is cleared before compile.

A configurable cooldown (default 15 s) is inserted between every experiment so the
GPU is not thermally/queue overloaded.

Examples:
    python warmed_latency_bench.py --iters 50 --warmup 10 --cooldown 15
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("bench")

ROOT = Path(__file__).resolve().parents[3]
SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--rajeshgangireddy--SAM3_OpenVINO"
    / "snapshots/844e4143273676daa3402f69c866f8a71f65067f"
)
FP16_DIR = SNAP / "openvino-fp16"
SELECTIVE_DIR = ROOT / "agent-results/sam3_int8_gpu_round2/openvino-int8_ptq_gpu_selective"
DATASET_ROOT = Path("/home/rgangire/workspace/data/prompt/geti_datasets/COCO")

_AVG = re.compile(r"Average:\s+([0-9.]+) ms")
_MED = re.compile(r"Median:\s+([0-9.]+) ms")
_FIRST = re.compile(r"First inference took\s+([0-9.]+) ms")


def _clear_cache(model_dir: Path) -> None:
    cache = model_dir / ".ov_cache"
    if cache.exists():
        shutil.rmtree(cache)


def bench_vision_encoder(model_dir: Path, niter: int) -> dict[str, float]:
    """Run benchmark_app on the isolated vision-encoder (warmed, sync)."""
    _clear_cache(model_dir)
    cmd = [
        "benchmark_app",
        "-m", str(model_dir / "vision-encoder.xml"),
        "-d", "GPU",
        "-hint", "latency",
        "-niter", str(niter),
        "-nireq", "1",
        "-shape", "[1,3,1008,1008]",
        "-api", "sync",
    ]
    out = subprocess.run(cmd, text=True, capture_output=True, check=True)
    text = out.stdout + out.stderr
    avg, med = _AVG.search(text), _MED.search(text)
    first = _FIRST.search(text)
    if not avg or not med:
        msg = f"Could not parse benchmark_app output:\n{text[-2000:]}"
        raise RuntimeError(msg)
    return {
        "median_ms": float(med.group(1)),
        "average_ms": float(avg.group(1)),
        "first_inference_ms": float(first.group(1)) if first else float("nan"),
    }


def bench_end_to_end(
    model_dir: Path, mode: str, dataset_name: str, warmup: int, iters: int
) -> dict[str, float]:
    """Warmed end-to-end predict() latency on one fixed target image.

    Uses the same dataset / fit path as the accuracy harness so the measured
    pipeline is identical to what produced the accuracy numbers.
    """
    from instantlearn.data import Sample
    from instantlearn.data.coco import COCODataset
    from instantlearn.data.lvis import LVISAnnotationMode
    from instantlearn.models.sam3 import SAM3OpenVINO
    from instantlearn.models.sam3.sam3 import Sam3PromptMode

    prompt_mode = {"text": Sam3PromptMode.CLASSIC, "canvas": Sam3PromptMode.CANVAS}[mode]

    ds = COCODataset(
        root=DATASET_ROOT / dataset_name,
        n_shots=1,
        annotation_mode=LVISAnnotationMode.INSTANCE,
    )
    ref_ds = ds.get_reference_dataset()
    tgt_ds = ds.get_target_dataset()

    _clear_cache(model_dir)
    model = SAM3OpenVINO(model_dir=str(model_dir), device="GPU", prompt_mode=prompt_mode)

    if mode == "canvas":
        model.fit([ref_ds[i] for i in range(len(ref_ds))])
    else:
        cats = ds.categories
        model.fit(Sample(categories=cats, category_ids=list(range(len(cats)))))

    sample = tgt_ds[0]
    target = Sample(image=sample.image, image_path=sample.image_path, categories=ds.categories)

    for _ in range(warmup):
        model.predict(target)

    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(target)
        times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "std_ms": statistics.pstdev(times),
        "min_ms": min(times),
    }


def cooldown(seconds: int, label: str) -> None:
    if seconds > 0:
        logger.info("Cooldown %ds before %s ...", seconds, label)
        time.sleep(seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--niter", type=int, default=200, help="benchmark_app sync iterations")
    parser.add_argument("--warmup", type=int, default=10, help="discarded end-to-end iterations")
    parser.add_argument("--iters", type=int, default=50, help="timed end-to-end iterations")
    parser.add_argument("--cooldown", type=int, default=15, help="seconds between experiments")
    parser.add_argument("--modes", nargs="+", default=["text", "canvas"])
    parser.add_argument("--dataset", default="Candies", help="COCO geti_dataset for E2E")
    args = parser.parse_args()

    variants = {"fp16": FP16_DIR, "selective": SELECTIVE_DIR}

    # 1) Isolated vision-encoder (benchmark_app).
    ve: dict[str, dict[str, float]] = {}
    first = True
    for name, d in variants.items():
        if not first:
            cooldown(args.cooldown, f"VE benchmark [{name}]")
        first = False
        ve[name] = bench_vision_encoder(d, args.niter)
        logger.info(
            "VE %-10s median=%.1fms avg=%.1fms first=%.1fms",
            name, ve[name]["median_ms"], ve[name]["average_ms"], ve[name]["first_inference_ms"],
        )

    ve_delta = (ve["selective"]["median_ms"] - ve["fp16"]["median_ms"]) / ve["fp16"]["median_ms"] * 100

    # 2) End-to-end pipeline.
    e2e: dict[tuple[str, str], dict[str, float]] = {}
    for mode in args.modes:
        for name, d in variants.items():
            cooldown(args.cooldown, f"E2E {mode} [{name}]")
            e2e[(mode, name)] = bench_end_to_end(d, mode, args.dataset, args.warmup, args.iters)
            r = e2e[(mode, name)]
            logger.info(
                "E2E %-6s %-10s median=%.1fms mean=%.1fms std=%.1fms min=%.1fms",
                mode, name, r["median_ms"], r["mean_ms"], r["std_ms"], r["min_ms"],
            )

    # Summary.
    print("\n================ WARMED LATENCY SUMMARY ================")
    print(f"Isolated vision-encoder (benchmark_app, GPU, {args.niter} sync iters):")
    print(f"  FP16       median {ve['fp16']['median_ms']:.1f} ms")
    print(f"  selective  median {ve['selective']['median_ms']:.1f} ms   ({ve_delta:+.1f}% vs FP16)")
    print(f"\nEnd-to-end pipeline (warmup={args.warmup}, iters={args.iters}, median):")
    print(f"  {'mode':8}{'FP16ms':>10}{'selms':>10}{'delta%':>9}")
    for mode in args.modes:
        f = e2e[(mode, "fp16")]["median_ms"]
        s = e2e[(mode, "selective")]["median_ms"]
        print(f"  {mode:8}{f:10.1f}{s:10.1f}{(s - f) / f * 100:+9.1f}")
    print("=======================================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
