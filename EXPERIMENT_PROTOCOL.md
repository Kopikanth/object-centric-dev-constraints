# Experiment protocol

## Dataset splits

### MOVi-A baseline

Input resolution is 64?64. The recorded run used 1,000 training videos and 120 held-out validation videos, seed 0, batch size 24, 30 epochs, and 6,990 steps.

### DAVIS 2017 TrainVal

The deterministic split contains 50 Train sequences for training, 10 held-out Train sequences for validation, and 30 labeled Val sequences for evaluation. This split is reported as DAVIS Val; it is not Test-Dev 2019. Test-Dev FG-ARI and mBO require ground-truth annotations.

### CO3D

For student index 268252, the selected sorted category range is 11?20. The target is 100 instances per category, divided into 80 training and 20 test instances. The exact category names and selected sequences are recorded in generated metadata.

## Conditions

| Phase | Dataset | Condition |
|---|---|---|
| 1 | MOVi-A | Baseline, 64?64 |
| 2 | DAVIS, CO3D | Blurred color, blur radius 4 |
| 3 | DAVIS, CO3D | Blurred grayscale; staged fine-tuning from blur 4/color 0 through blur 2/color 0.5 to blur 0/color 1 |

Condition preprocessing preserves sequence membership and masks. `prepare_conditioned.py` exposes blur radius, grayscale, and color-strength parameters.

## Metrics and artifacts

DAVIS evaluation records FG-ARI and mBO. Each completed run should preserve its configuration, exact split manifest, checkpoint selection metadata, aggregate metrics, per-sequence or per-video CSV, and sample visualizations. Checkpoints and raw datasets are excluded from the repository snapshot.

## Execution status

The phase 1 MOVi-A run is recorded in `results/phase1_train_log.txt` and `results/phase1_eval_log.txt`. Phase 2 and phase 3 code is present, but no real-data run outputs for those phases are included in this snapshot. No estimates are reported as measured results.
