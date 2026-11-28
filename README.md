# Object-centric learning with developmental constraints — Phase 1

**Task 1:** run the authors' STEVE code (64x64 input) and report FG-ARI on a dataset provided by its repository (MOVi-A).

> **Status:** code is prepared. The result and configuration tables below are **blank until you run the notebook** — fill in every `TODO`.

## Method and data
- **Model:** STEVE (Singh, Wu & Ahn, NeurIPS 2022), official PyTorch code: https://github.com/singhgautam/steve
  - `steve/` contains the `evaluate` branch of that repo (training code is identical to `master`; the branch adds `ari.py`, `eval_fgari_video.py`, `download_movi_with_masks.py` and a mask-aware dataset class).
- **Dataset:** MOVi-A (Kubric), downloaded with the authors' scripts.
  - Training: MOVi-A `train` split (first `TODO` videos). `train.py` internally uses 70 % of these for training and the next 15 % for validation / best-checkpoint selection.
  - Test: MOVi-A `validation` split with ground-truth masks (first `TODO` videos), never seen in training.
- **Input resolution:** 64x64 (`--image_size 64`). Frames are downloaded at 128x128 and resized to 64x64 by the data loader.
- **Metric:** video-level FG-ARI (`steve/eval_fgari_video.py`): the background mask (index 0) is excluded; the ARI is computed over the foreground ground-truth masks. mBO and sample images are not required in this phase.

## Changes to the authors' code
1. `download_movi.py`, `download_movi_with_masks.py`: added `--max_videos` to download a subset (Kaggle disk/time limits).
2. Nothing else in model/training code was modified.

## Training configuration
Defaults from `train.py` unless listed. Fill the table with what you actually ran.

| Setting | Value |
|---|---|
| image_size | 64 |
| ep_len | 3 (train) / 6 (eval) |
| batch_size | TODO |
| epochs | TODO (default 500; reduced because of compute limits) |
| num_slots | 15 |
| lr_dvae / lr_enc / lr_dec | 3e-4 / 1e-4 / 3e-4 |
| lr_warmup_steps / lr_half_life / tau_steps | TODO (scaled down with the reduced run) |
| seed | TODO |
| training videos | TODO |
| test videos | TODO |
| GPU / total training time | TODO |

## Results (Phase 1)

| Dataset | Model | Input | Train videos | Test videos | FG-ARI (%) |
|---------|-------|-------|--------------|-------------|------------|
| MOVi-A  | STEVE | 64x64 | 1000         | 120         | 30.37      |

FG-ARI is the video-level foreground ARI from `steve/eval_fgari_video.py`, computed on
120 held-out videos from the MOVi-A validation split (480 episodes, background excluded).
Evaluated with the best-validation-loss checkpoint (epoch 29, val loss 193.69).

Training was reduced compared with the paper (30 epochs / 6,990 steps instead of 200k steps)
because of compute limits. Single seed (0), one T4 GPU on Google Colab, ~2 hours.
Validation loss fell from 1151.9 (epoch 1) to 193.7 (epoch 29).
## How to reproduce (Kaggle, GPU + Internet on)

```bash
git clone <this-repo-url> && cd <repo>/steve
pip install -q -r ../requirements.txt

# 1. data (subset sizes are examples; adjust to your limits)
python download_movi.py            --level a --split train      --image_size 128 --max_videos 1000 --out_path /kaggle/working/data/
python download_movi_with_masks.py --level a --split validation --image_size 128 --max_videos 100  --out_path /kaggle/working/eval_data/ --max_num_objs 25

# 2. train (64x64). Scale schedule flags if you cut epochs.
python train.py --data_path "/kaggle/working/data/*" --log_path /kaggle/working/logs/ \
    --image_size 64 --epochs 30 --batch_size 24 \
    --lr_warmup_steps 3000 --lr_half_life 25000 --tau_steps 3000

# 3. resume after a session limit (checkpoints are written to the timestamped log dir each epoch)
python train.py ... --checkpoint_path /kaggle/working/logs/<timestamp>/checkpoint.pt.tar

# 4. evaluate FG-ARI on the held-out videos
python eval_fgari_video.py --data_path "/kaggle/working/eval_data/*" \
    --trained_model_paths /kaggle/working/logs/<timestamp>/best_model.pt --image_size 64
```
The final printed line (`FG-ARI MEAN = ...`) after the last batch is the number to report. A ready-to-run version is in `kaggle_phase1.ipynb`.

## Notes
- Training stops when `--epochs` is reached; to continue past a session limit, resume from `checkpoint.pt.tar` as shown (a new timestamped log folder is created each run).
- Reduced iterations/dataset size relative to the paper are due to Kaggle limits.

## Reference
Singh, G., Wu, Y.-F., Ahn, S. *Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos.* NeurIPS 2022. (Authors' code licensed per `steve/LICENSE`.)
