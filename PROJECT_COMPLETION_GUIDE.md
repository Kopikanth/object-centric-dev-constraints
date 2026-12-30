# Project completion guide

This guide follows the assignment brief, the shared Claude chat, and the current project archive. The assignment brief controls when a later chat message interprets it differently.

## Already completed

Phase 1 was run in Colab with STEVE on MOVi-A at 64x64. The supplied logs record 1,000 training videos, 120 held-out videos from the MOVi-A validation split, 30 epochs (6,990 steps), batch 24, seed 0, one T4, and FG-ARI 30.373 (report 30.37%). Preserve this result and split description in the README.

The shared chat says the phase 2 code was checked on a synthetic DAVIS-style dataset. The provided project ZIP has no real DAVIS run results. Treat phases 2 and 3 as unfinished until you have real-data metrics and sample images.

## Phase mapping

| Phase | Required work | Datasets |
|---|---|---|
| 1 | Task 1 baseline and FG-ARI | MOVi-A (already completed) |
| 2 | Task 2.a: blur videos, train, test, report metrics | DAVIS 2017 and CO3D |
| 3 | Task 2.b: blurred grayscale; Task 3: fine-tune while reducing blur and restoring color | DAVIS 2017 and CO3D |

The shared Claude chat later places CO3D only in phase 3. That conflicts with the brief’s instruction to apply Task 2.a to each dataset listed under Task 2. This guide therefore includes CO3D in the phase 2 blur run.

## First resolve DAVIS test evaluation

The brief names DAVIS Test-Dev 2019. FG-ARI and mBO need ground-truth masks. Check the [DAVIS dataset page](https://davischallenge.org/davis2017/code.html) and ask your instructor whether they can provide Test-Dev masks or approve a labeled fallback. The existing notebook’s fallback is: train on 50 DAVIS Train sequences, validate on 10 held-out DAVIS Train sequences, test on the 30 DAVIS Val sequences. If approved, call it “DAVIS 2017 Val fallback,” not Test-Dev.

Keep the same exact train/validation/test split for all conditions. Save each split list with the results.

## Phase 2: blur, on DAVIS and CO3D

Choose and document one blur strength. The examples use Gaussian radius 4 on stored 128x128 images. Keep the blur radius and evaluation protocol identical across datasets/conditions.

### DAVIS

1. Open `phase2_davis.ipynb` in Colab, choose a GPU, then run its setup, download, and DAVIS preparation cells. Keep the split lists.
2. Create blurred copies, preserving labels:

```bash
python steve/prepare_conditioned.py --src '/content/davis/train/*' --out /content/davis_blur/train --blur_radius 4
python steve/prepare_conditioned.py --src '/content/davis/val/*'   --out /content/davis_blur/val   --blur_radius 4
python steve/prepare_conditioned.py --src '/content/davis/test/*'  --out /content/davis_blur/test  --blur_radius 4
```

3. Train and evaluate on the conditioned folders, writing logs to persistent Drive storage:

```bash
cd /content/repo/steve
python train.py --data_path '/content/davis_blur/train/*' --val_data_path '/content/davis_blur/val/*' \
  --log_path /content/drive/MyDrive/steve_phase2/davis_blur --image_size 64 \
  --epochs EPOCHS --batch_size BATCH --lr_warmup_steps WARMUP \
  --lr_half_life HALF_LIFE --tau_steps TAU_STEPS --num_workers 2
python eval_davis.py --model_path /content/drive/MyDrive/steve_phase2/davis_blur/RUN/best_model.pt \
  --data_path '/content/davis_blur/test/*' --image_size 64 --out_dir /content/repo/results/phase2/davis_blur
```

Replace `RUN` with the timestamped training folder. Run a short smoke training first. For the real run, calculate steps per epoch from the prepared data and batch size. Scale warmup and tau to about 15% of total steps and half-life to about 125%, following phase 1. Resource-reduced training is allowed; document the actual count.

### CO3D (student index 268252 is even)

The required subset is sorted categories 11–20, 100 videos per category, with 80 train and 20 test in each. The [official CO3D repository](https://github.com/facebookresearch/co3d) supports category-filtered download and describes the sequence image/mask folders consumed by the converter. Download only the ten needed categories; the full release is very large.

1. In Colab, clone the official CO3D tools and print the category names for this index:

```bash
git clone https://github.com/facebookresearch/co3d.git /content/co3d_tools
python - <<'PY'
import json
cats = sorted(c for c in json.load(open('/content/co3d_tools/co3d/links.json', encoding='utf8'))['full']
              if c.upper() != 'METADATA')
print(cats[10:20])
PY
```

2. Download exactly those categories. The official downloader accepts a comma-separated category list; this cell derives it from the same official list and starts the filtered download:

```bash
CO3D_CATS=$(python - <<'PY'
import json
cats = sorted(c for c in json.load(open('/content/co3d_tools/co3d/links.json', encoding='utf8'))['full']
              if c.upper() != 'METADATA')
print(','.join(cats[10:20]))
PY
)
mkdir -p /content/CO3D
python /content/co3d_tools/co3d/download_dataset.py --download_folder /content/CO3D \
  --download_categories "$CO3D_CATS" --clear_archives_after_unpacking
```

Keep `category_to_subset_name_list.json` in the dataset root. Check free disk space before starting; a ten-category download can still be substantial. The official tools document the selected-category option and download layout in the [CO3D repository](https://github.com/facebookresearch/co3d).
3. Convert the downloaded sequences into STEVE folders:

```bash
python steve/prepare_co3d.py --co3d_root /content/CO3D --out /content/co3d_prepared \
  --student_index 268252 --seed 0 --instances_per_category 100 --train_per_category 80
```

Check `meta.json`: it should list 10 categories and 1,000 selected videos total (800 train, 200 test). If any selected category has fewer than 100 sequences containing `images/` and `masks/`, record the shortfall and ask the instructor how to handle it. Do not silently replace a category.
4. Make blurred copies of train and test. Use an internal train/validation split within the 80 training videos per category. Train STEVE at 64x64, then use `eval_davis.py` on the 20 held-out videos per category. Save the test metrics, split provenance, and sample images under `results/phase2/co3d_blur/`.

## Phase 3: blurred grayscale and gradual fine-tuning

Run both parts on both datasets using the phase 2 splits.

### Task 2.b: blurred grayscale

Make the same blur condition as phase 2 and add `--grayscale` (equivalent to `--color_strength 0`). Train a model on the blurred grayscale training videos, then evaluate on the matching blurred grayscale test set. Save results under `results/phase3/<dataset>_gray_blur/`.

```bash
python steve/prepare_conditioned.py --src '/content/davis/train/*' \
  --out /content/davis_gray_blur/train --blur_radius 4 --grayscale
```

Repeat for validation/test and CO3D. Keep masks unchanged.

### Task 3: fine-tune with a curriculum

Start from the phase 2 blurred-color checkpoint and fine-tune through conditions that reduce blur and restore color. `prepare_conditioned.py` provides `--color_strength`: 0 means grayscale, 1 means full color, and intermediate values blend them. A simple three-stage schedule is `(blur 4, color 0)`, `(blur 2, color 0.5)`, `(blur 0, color 1)`. Prepare train/validation inputs for each stage, keep stage order the same for both datasets, and resume each stage from the preceding `checkpoint.pt.tar`. Evaluate only the final stage’s best checkpoint on the held-out test set. Save stage configs, metrics, CSVs, and sample images under `results/phase3/<dataset>_curriculum/`.

If the instructor interprets the fine-tuning initialization differently, document the chosen starting checkpoint and why. The future-frame target is explicitly optional for MSc in CS students in the assignment brief.

## Files to add to the existing GitHub repository

Keep the phase 1 files. Merge additions at the repository root; do not upload a wrapper folder named `repo/` and do not replace the entire project with a partial additions ZIP. Add or update the DAVIS scripts, CO3D/condition scripts, phase notebooks, split lists, metrics JSON/CSV, and sample PNGs. Do not upload raw datasets or large `.pt` checkpoints.

Suggested results rows:

- DAVIS blurred color (phase 2)
- CO3D blurred color (phase 2)
- DAVIS blurred grayscale (phase 3)
- CO3D blurred grayscale (phase 3)
- DAVIS curriculum fine-tuning (phase 3)
- CO3D curriculum fine-tuning (phase 3)

An RGB control on DAVIS/CO3D helps show whether blur changes performance. Add it if compute allows and label it as a control.

From the existing local repository root, stage only intended changes and review them before committing:

```bash
git status
git add README.md project_config.json PROJECT_COMPLETION_GUIDE.md \
  steve/prepare_co3d.py steve/prepare_conditioned.py phase2_davis.ipynb tests results
git diff --cached --stat
git commit -m "Add blurred video experiments and phase 3 pipeline"
git push
```

If your phase 2 package has a newer `steve/train.py` with `--val_data_path`, merge it into the existing file so phase 1 still runs. Check GitHub afterwards: `README.md`, `steve/`, notebooks, and `results/` should be at the repository root.
