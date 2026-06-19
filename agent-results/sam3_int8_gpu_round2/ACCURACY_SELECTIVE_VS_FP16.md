# Selective W8A8 PTQ — Accuracy vs FP16 (fresh harness)

**Model:** SAM3 OpenVINO, selective W8A8 PTQ on vision-encoder
(`IgnoredScope(types=["Softmax","MVN","Gelu"]`, preset PERFORMANCE, 200 calib),
FP16 for text/geometry/decoder sub-models.

**Harness:** `scripts/accuracy_selective_ptq.py` — instance-level greedy-IoU F1
(IoU≥0.5), COCODataset 1-shot split, geti_datasets COCO/{Candies,Potatoes,Nuts,LED},
Arc B60 GPU. `.ov_cache` cleared before each run.

> Numbers are not bit-identical to `OpenVINO_SAM3_extended.csv` (different private
> harness), but use the same datasets, splits, prompt modes and an equivalent F1.

## Results (this run)

| Mode   | Dataset  | FP16 F1 | Selective F1 | FP16 IoU | Selective IoU | ΔF1 |
|--------|----------|---------|--------------|----------|---------------|------|
| text   | Candies  | 0.9913  | 0.9913       | 0.9450   | 0.9437        | 0.000 |
| text   | Potatoes | 1.0000  | 1.0000       | 0.9852   | 0.9849        | 0.000 |
| text   | Nuts     | 0.7012  | 0.7016       | 0.9715   | 0.9710        | +0.000 |
| text   | LED      | 0.0000  | 0.0000       | 0.0000   | 0.0000        | 0.000 |
| canvas | Candies  | 0.9913  | 0.9913       | 0.9402   | 0.9387        | 0.000 |
| canvas | Potatoes | 1.0000  | 1.0000       | 0.9826   | 0.9824        | 0.000 |
| canvas | Nuts     | 0.9058  | 0.9409       | 0.9181   | 0.9679        | +0.035 |
| canvas | LED      | 0.7327  | 0.7660       | 0.8473   | 0.8496        | +0.033 |

## Conclusion

- Selective PTQ **matches FP16** on all text/canvas datasets and **slightly beats**
  it on canvas Nuts/LED. Mean |ΔF1| ≈ 0.009, no regression.
- The earlier **fully-PTQ** variant (`int8_ptq_E`) collapsed to F1=0 on text/canvas
  (Candies, LED, Nuts). Keeping Softmax/MVN/Gelu in FP16 **fixes the collapse**.
- LED text = 0 for **both** FP16 and selective — a model/prompt limitation, not a
  quantization artifact (consistent with the reference CSV).

## Latency

Measured with [warmed_latency_bench.py](scripts/warmed_latency_bench.py) (Arc B60 GPU,
warmup discarded, 15 s cooldown between every experiment). Two distinct measurements,
do not conflate them:

### Isolated vision-encoder (`benchmark_app`, GPU, 200 sync iters)

| Variant | Median (ms) | vs FP16 |
|---|---:|---:|
| FP16 | 333.0 | — |
| selective W8A8 | 258.0 | **−22.5 %** |

Confirms OMEGA's −23.6 %. The selective PTQ vision-encoder is genuinely ~22 % faster
in isolation, warmed and steady-state.

### End-to-end pipeline (warmup=10, 30 timed iters, median)

| Mode | FP16 (ms) | selective (ms) | delta |
|---|---:|---:|---:|
| text   | 454.4 | 639.0 | **+40.6 %** |
| canvas | 740.4 | 871.6 | **+17.7 %** |

This is now a **proper warmed benchmark** (per-iter std 2–8 ms, not the noisy cold
harness numbers from before), and it confirms the end-to-end pipeline is **slower** with
the selective INT8 vision-encoder — the result is real, not a measurement artifact.

**Why the VE win does not surface end-to-end:** the VE runs once per image and saves
~75 ms in isolation, but in the full pipeline the INT8 VE feeds **unchanged FP16**
text/geometry/decoder stages. The FP16↔INT8 reformat at the VE output boundary, plus
GPU precision-conversion of the INT8 feature maps consumed by FP16 decoders, adds more
overhead than the VE saves. Net effect: full pipeline regresses.

**Verdict: accuracy passes (matches FP16) → cleared for publish. The only proven speed
win is the isolated vision-encoder (−22.5 %). End-to-end latency on this hardware/runtime
regresses (+18 % to +41 %); a real pipeline speedup would require quantizing or
reformat-fusing the downstream FP16 stages too, not just the vision-encoder.**

## Known caveat

GPU `.ov_cache` reuse produced 0 predictions on a stale INT8 cache. Always clear
`<model_dir>/.ov_cache` after swapping the vision-encoder IR. The harness does this
automatically.
