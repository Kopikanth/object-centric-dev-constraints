# Object-centric learning with developmental constraints — Phase 1

**Task 1:** run the authors' STEVE code (64x64 input) and report FG-ARI on a dataset provided by its repository (MOVi-A).

## Results (Phase 1)

| Dataset | Model | Input | Train videos | Test videos | FG-ARI (%) |
|---------|-------|-------|--------------|-------------|------------|
| MOVi-A  | STEVE | 64x64 | 1000         | 120         | **30.37**  |

FG-ARI is the video-level foreground ARI from `steve/eval_fgari_video.py`, computed on
120 held-out videos from the MOVi-A validation split (480 six-frame episodes, background excluded).
It was evaluated with the best-validation-loss checkpoint (epoch 29, validation loss 193.69).
Single seed (0), so no variance across seeds is reported.

Training was reduced compared with the paper (30 epochs / 6,990 steps instead of 200k steps)
because of compute limits. One T4 GPU on Google Colab, about 2 hours.
Validation loss fell from 1151.9 (epoch 1) to 193.7 (epoch 29) and was still improving slowly.

Logs: the evaluation output is in `results/phase1_eval_log.txt`, and the full training and
evaluation output is saved in `phase1_steve.ipynb`.

## Method and data
- **Model:** STEVE (Singh, Wu & Ahn, NeurIPS 2022), official PyTorch code: https://github.com/singhgautam/steve
  - `steve/` contains the `evaluate` branch of that repo (training code is identical to `master`; the branch adds `ari.py`, `eval_fgari_video.py`, `download_movi_with_masks.py` and a mask-aware dataset class).
- **Dataset:** MOVi-A (Kubric), downloaded with the authors' scripts.
  - Training: first 1000 videos of the MOVi-A `train` split. `train.py` internally uses 70 % of these for training and the next 15 % for validation / best-checkpoint selection.
  - Test: first 120 videos of the MOVi-A `validation` split, downloaded with ground-truth masks and never used in training. (This is MOVi's own validation split, used here as the test set; it is separate from the internal validation split used by `train.py`.)
- **Input resolution:** 64x64 (`--image_size 64`). Frames are downloaded at 128x128 and resized to 64x64 by the data loader.
- **Metric:** video-level FG-ARI (`steve/eval_fgari_video.py`): the background mask (index 0) is excluded and the ARI is computed over the foreground ground-truth masks. mBO and sample images are not required in this phase.

## Changes to the authors' code
1. `download_movi.py`, `download_movi_with_masks.py`: added `--max_videos` to download a subset (limited compute and time).
2. Nothing else in the model or training code was modified.

## Training configuration
Defaults from `train.py` unless listed.

| Setting | Value |
|---|---|
| image_size | 64 |
| ep_len | 3 (train) / 6 (eval) |
| batch_size | 24 |
| epochs | 30 (233 steps per epoch, 6,990 steps in total; paper default is 500 epochs / 200k steps) |
| num_slots | 15 |
| lr_dvae / lr_enc / lr_dec | 3e-4 / 1e-4 / 3e-4 |
| lr_warmup_steps / lr_half_life / tau_steps | 1048 / 8737 / 1048 (scaled to the shortened run: 15 % / 125 % / 15 % of total steps) |
| seed | 0 (default) |
| training videos | 1000 |
| test videos | 120 |
| GPU / total training time | 1x Tesla T4 (Google Colab) / about 2 hours |

## How to reproduce (Google Colab, GPU runtime with Internet)

```bash
git clone <this-repo-url> repo && cd repo/steve
pip install -q -r ../requirements.txt

# 1. data (MOVi-A streamed from gs://kubric-public, about 10 minutes)
python download_movi.py            --level a --split train      --image_size 128 --max_videos 1000 --out_path /content/data/
python download_movi_with_masks.py --level a --split validation --image_size 128 --max_videos 120  --out_path /content/eval_data/ --max_num_objs 25

# 2. train (64x64), 30 epochs
python train.py --data_path "/content/data/*" --log_path /content/logs/ \
    --image_size 64 --epochs 30 --batch_size 24 \
    --lr_warmup_steps 1048 --lr_half_life 8737 --tau_steps 1048

# 3. (optional) resume after a session limit; a checkpoint is written to the timestamped log folder each epoch
python train.py ... --checkpoint_path /content/logs/<timestamp>/checkpoint.pt.tar

# 4. evaluate FG-ARI on the held-out videos
python eval_fgari_video.py --data_path "/content/eval_data/*" \
    --trained_model_paths /content/logs/<timestamp>/best_model.pt --image_size 64
```
The final printed line (`FG-ARI MEAN = ...` after batch 20) is the reported number. The same steps are in `phase1_steve.ipynb`. The commands also work on any GPU machine or Kaggle if you change the paths. Colab deletes `/content` when a session ends, so copy `logs/` to Google Drive if you want to keep checkpoints.

## Notes
- Training stops when `--epochs` is reached. To continue past a session limit, resume from `checkpoint.pt.tar` as shown above (each run creates a new timestamped log folder).
- Reduced iterations and dataset size relative to the paper are due to compute limits, so the FG-ARI should not be compared directly with the paper's numbers.

## References
- Singh, G., Wu, Y.-F., Ahn, S. *Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos.* NeurIPS 2022. https://openreview.net/pdf?id=eYfIM88MTUE
- Authors' code (licensed per `steve/LICENSE`): https://github.com/singhgautam/steve
- Project page: https://sites.google.com/view/slot-transformer-for-videos
