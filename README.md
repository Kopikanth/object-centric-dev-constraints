# Object-centric learning with developmental constraints

## Project status

| Phase | Assignment work | Current evidence |
|---|---|---|
| 1 | STEVE baseline, 64x64, FG-ARI | MOVi-A completed: 30.373% FG-ARI (report 30.37%), 1,000 train / 120 held-out videos, 30 epochs, 6,990 steps, one Colab T4, seed 0. Logs are under `results/phase1_*_log.txt`. |
| 2 | Task 2.a: blur and train/test | DAVIS and CO3D runs and metrics still need to be produced. |
| 3 | Task 2.b: blurred grayscale; Task 3: fine-tune with blur reduction and color restoration | Runs and metrics still need to be produced for DAVIS and CO3D. |

The assignment says to apply Task 2.a to each dataset listed under Task 2, so phase 2 covers both DAVIS and CO3D. A later interpretation in the shared Claude conversation placed CO3D only in phase 3; that conflicts with the assignment wording. Follow the assignment brief unless your instructor clarifies otherwise.

The archive contains no phase 2/3 checkpoints, measured metrics, or sample segmentations. Do not report estimates. Your even student index is 268252; `project_config.json` records CO3D categories 11–20, seed 0, and the required 100 instances per category (80 train, 20 test).

## Files

- `steve/`: STEVE model, training, evaluation, DAVIS and CO3D conversion, and condition preprocessing.
- `kaggle_phase1.ipynb`: Colab notebook for the completed MOVi-A phase 1 run.
- `phase2_davis.ipynb`: DAVIS preparation/training/evaluation pipeline. Use the blur preprocessor and the instructions in `PROJECT_COMPLETION_GUIDE.md` to run the assignment’s phase 2 condition.
- `phase2_davis_trainval_blur.ipynb`: Colab run for blurred-color DAVIS TrainVal, using 50 train / 10 validation / 30 labeled DAVIS Val test sequences.
- `phase3_davis_trainval_conditions.ipynb`: Colab run for blurred grayscale and curriculum fine-tuning on the same DAVIS split.
- `co3d_phase2_phase3_colab.ipynb`: Colab pipeline for even-index CO3D categories 11–20, phase 2 blur, and phase 3 conditions.
- `tests/test_davis_pipeline.py`: DAVIS metric/pipeline self-test.
- `PROJECT_COMPLETION_GUIDE.md`: phase-by-phase remaining steps, commands, split guidance, and submission checklist.
- `results/local_run_status.txt`: checks attempted in the local workspace and why GPU runs could not be executed there.

## Phase 1 result

| Dataset | Model | Input | Train videos | Held-out videos | FG-ARI (%) |
|---|---|---:|---:|---:|---:|
| MOVi-A | STEVE | 64x64 | 1,000 | 120 | 30.37 |

The held-out videos are from MOVi-A’s validation split. The model was trained for 30 epochs (6,990 steps), batch size 24, seed 0. The selected checkpoint was `best_model.pt` from epoch 29 (validation loss 193.69). The reduced run used one Tesla T4 and took about two hours.

## Complete the remaining runs

Use a GPU notebook runtime (the existing notebooks use `/content` paths; Colab is the direct fit). Keep checkpoints and logs on persistent Drive storage. The assignment allows reduced training when resources are limited; report actual steps, split sizes, seed, hardware, and any reductions.

1. Resolve the DAVIS test split with your instructor. Test-Dev 2019 needs masks for FG-ARI and mBO. If your instructor approves the existing labeled DAVIS Val fallback, report it as DAVIS Val and do not call it Test-Dev.
2. Run Task 2.a on DAVIS and CO3D with blurred color inputs. Use identical splits for later conditions and save `metrics.json`, CSVs, sample PNGs, and split metadata.
3. Run Task 2.b on both datasets with blurred grayscale inputs.
4. Fine-tune from the phase 2 blurred checkpoint using a documented curriculum that reduces blur and restores color. `prepare_conditioned.py` supports `--color_strength 0` (grayscale), `1` (full color), and intermediate blends.
5. Fill the results table and add the real results and qualitative samples to this repository. The future-frame extension is optional for MSc in CS students per the brief.

Detailed commands and the CO3D even-index setup are in [`PROJECT_COMPLETION_GUIDE.md`](PROJECT_COMPLETION_GUIDE.md). The official CO3D tools allow category-filtered downloads and document the expected image/mask folder layout in the [CO3D repository](https://github.com/facebookresearch/co3d).

## Results table to complete

| Dataset / condition | Phase | FG-ARI (%) | mBO (%) | Test split / count |
|---|---:|---:|---:|---|
| MOVi-A RGB baseline | 1 | 30.37 | Not required | MOVi-A validation, 120 videos |
| DAVIS blurred color | 2 | Pending | Pending | Pending |
| CO3D blurred color | 2 | Pending | Pending | Pending |
| DAVIS blurred grayscale | 3 | Pending | Pending | Pending |
| CO3D blurred grayscale | 3 | Pending | Pending | Pending |
| DAVIS curriculum fine-tuning | 3 | Pending | Pending | Pending |
| CO3D curriculum fine-tuning | 3 | Pending | Pending | Pending |

An RGB control on DAVIS and CO3D is useful for comparing the blur effect, if compute allows. Keep it clearly labeled as a control.

## GitHub update

Merge the additions into the existing repository root; do not put them under an extra wrapper directory or replace the phase 1 files. Keep raw datasets and large `.pt` checkpoints out of Git. Review `git status` and `git diff --cached --stat`, commit the intended source/notebook/results changes, then push.

## License

The STEVE source license is included at `steve/LICENSE`. Follow the dataset terms for DAVIS and CO3D.
