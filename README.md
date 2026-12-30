# Object-Centric Learning with Developmental Constraints

This repository contains a STEVE-based video object-centric learning project and Colab/Kaggle experiment notebooks. Experiments use MOVi-A, DAVIS 2017, and the index-selected CO3D subset.

## Experiment design

- **Phase 1:** STEVE baseline on MOVi-A at 64?64.
- **Phase 2:** blurred-color condition on DAVIS and CO3D.
- **Phase 3:** blurred-grayscale condition and staged fine-tuning as blur decreases and color returns, on DAVIS and CO3D.
- **CO3D subset:** student index 268252 is even; sorted categories 11?20 are selected, with up to 100 instances per category (80 train, 20 test).
- **DAVIS split:** 50 Train sequences for training, 10 held-out Train sequences for validation, and 30 labeled DAVIS Val sequences for evaluation. This is a labeled Val fallback and is not Test-Dev 2019.

## Results status

Phase 1 was run in Colab on MOVi-A at 64?64: 1,000 training videos, 120 held-out validation videos, 30 epochs, 6,990 steps, batch size 24, seed 0, and a Tesla T4. The recorded FG-ARI is 30.373% (30.37%). The selected checkpoint is epoch 29 with validation loss 193.69.

The repository snapshot contains phase 2 and phase 3 pipelines, but no completed real-data runs, checkpoints, measured metrics, or sample segmentations for those phases. Their results must be reported only after execution. Test-Dev 2019 metrics require corresponding ground-truth annotations.

## Files

- `kaggle_phase1.ipynb` ? MOVi-A baseline notebook.
- `phase2_davis.ipynb` ? DAVIS preparation, training, and evaluation pipeline.
- `phase2_davis_trainval_blur.ipynb` ? DAVIS TrainVal blurred-color experiment.
- `phase3_davis_trainval_conditions.ipynb` ? DAVIS grayscale and curriculum experiments.
- `co3d_phase2_phase3_colab.ipynb` ? CO3D condition and training pipeline.
- `steve/` ? model, data utilities, training, preprocessing, and evaluation code.
- `project_config.json` ? dataset and experiment configuration.
- `EXPERIMENT_PROTOCOL.md` ? condition definitions, splits, and output schema.
- `results/` ? recorded phase 1 logs and run status.

## Data and outputs

Raw datasets and large `.pt` checkpoints are not stored in this repository. Experiment outputs include configuration, split manifests, metrics, CSV summaries, sample visualizations, and executed notebooks. Dataset instructions and licensing are provided by the respective dataset sources. STEVE source attribution and licensing are retained in `steve/LICENSE`.
