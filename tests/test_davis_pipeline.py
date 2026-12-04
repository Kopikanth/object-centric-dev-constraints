"""Self-contained check of the Phase 2 code on a tiny synthetic DAVIS-like dataset (no downloads, CPU is enough).

Run from the repository root:   python tests/test_davis_pipeline.py
It tests: metrics (hand-computed cases + equivalence with the authors' evaluate_ari), prepare_davis.py,
the training data loader, and eval_davis.py end to end with a randomly initialised STEVE model.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEVE_DIR = os.path.join(ROOT, 'steve')
sys.path.insert(0, STEVE_DIR)

from davis_metrics import fg_ari_episode, mbo_frame_level, mbo_video_level  # noqa: E402

failures = []


def check(name, cond, extra=''):
    print(('PASS  ' if cond else 'FAIL  ') + name + (f'   {extra}' if extra else ''))
    if not cond:
        failures.append(name)


# ------------------------------------------------------------------ 1. metrics
rng = np.random.RandomState(0)
T, H, W, S = 3, 32, 32, 15
gt = np.zeros((T, H, W), dtype=np.int64)
gt[:, 4:14, 4:14] = 1
gt[:, 18:30, 16:28] = 2
perfect = np.zeros_like(gt)
perfect[gt == 1] = 3
perfect[gt == 2] = 7
ari, n = fg_ari_episode(gt, perfect, S)
check('perfect segmentation: FG-ARI = 1', abs(ari - 1.0) < 1e-12 and n == 2)
check('perfect segmentation: mBO = 1 (frame & video)',
      np.allclose(mbo_frame_level(gt, perfect, S), 1.0) and np.allclose(mbo_video_level(gt, perfect, S), 1.0))

rand = rng.randint(0, S, size=(T, H, W))
ari_r, _ = fg_ari_episode(gt, rand, S)
check('random slots: FG-ARI close to 0', abs(ari_r) < 0.05, f'(got {ari_r:.4f})')

single = np.zeros((T, H, W), dtype=np.int64)
single[:, 8:24, 8:24] = 1
whole = np.zeros_like(single)
whole[single == 1] = 2
split = whole.copy()
split[:, :16, :] = np.where(single[:, :16, :] == 1, 5, split[:, :16, :])
check('single object in one slot: FG-ARI = 1', abs(fg_ari_episode(single, whole, S)[0] - 1.0) < 1e-12)
check('single object split over 2 slots: FG-ARI = 0 (metric limitation)', abs(fg_ari_episode(single, split, S)[0]) < 1e-12)

empty = np.zeros((T, H, W), dtype=np.int64)
check('episode without foreground is skipped', fg_ari_episode(empty, perfect, S)[0] is None)

g1 = np.zeros((1, 20, 20), dtype=np.int64)
g1[0, 5:15, 5:15] = 1                      # 100 px
p1 = np.zeros_like(g1)
p1[0, 5:10, 5:15] = 1                      # covers half of the object (50 px), nothing outside
check('mBO of a half-covered object = 0.5', abs(mbo_frame_level(g1, p1, S)[0] - 0.5) < 1e-12)
absent = np.zeros((2, 20, 20), dtype=np.int64)
absent[0, 5:15, 5:15] = 1                  # object visible only in frame 0
check('objects absent from a frame are not counted in frame-level mBO',
      len(mbo_frame_level(absent, np.zeros_like(absent), S)) == 1)

# equivalence with the authors' evaluate_ari (torch)
import torch  # noqa: E402
from ari import evaluate_ari  # noqa: E402

for trial in range(3):
    g = rng.randint(0, 4, size=(T, H, W))                       # 0 = bg, 1..3 objects
    p = (g * 2 + rng.randint(0, 2, size=g.shape) * (rng.rand(*g.shape) < 0.3)) % S
    mine, k = fg_ari_episode(g, p, S)
    true_fg = torch.stack([torch.from_numpy(g == i) for i in range(1, 4)]).float().reshape(1, 3, -1)
    pred_scores = torch.nn.functional.one_hot(torch.from_numpy(p), S).permute(3, 0, 1, 2).float().reshape(1, S, -1)
    theirs = evaluate_ari(true_fg, pred_scores)
    check(f"FG-ARI equals the authors' evaluate_ari (trial {trial})", abs(mine - theirs) < 1e-9,
          f'(mine {mine:.6f}, authors {theirs:.6f})')

# ------------------------------------------------------------------ 2. fake DAVIS + prepare_davis.py
tmp = tempfile.mkdtemp()
davis = os.path.join(tmp, 'DAVIS')
spec = {'seqA': (20, 2), 'seqB': (14, 1), 'seqC': (13, 2)}   # frames, objects
for seq, (nf, nobj) in spec.items():
    os.makedirs(os.path.join(davis, 'JPEGImages', '480p', seq))
    os.makedirs(os.path.join(davis, 'Annotations_unsupervised', '480p', seq))
    for t in range(nf):
        img = np.full((54, 96, 3), 90, dtype=np.uint8)
        lab = np.zeros((54, 96), dtype=np.uint8)
        for o in range(1, nobj + 1):
            x, y = 6 + 30 * (o - 1) + t, 10 + 12 * (o - 1)
            img[y:y + 20, x:x + 22] = (200 * (o == 1) + 40, 200 * (o == 2) + 40, 120)
            lab[y:y + 20, x:x + 22] = o
        Image.fromarray(img).save(os.path.join(davis, 'JPEGImages', '480p', seq, f'{t:05}.jpg'))
        pal = Image.fromarray(lab, 'P')
        pal.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * (768 - 9))
        pal.save(os.path.join(davis, 'Annotations_unsupervised', '480p', seq, f'{t:05}.png'))
os.makedirs(os.path.join(davis, 'ImageSets', '2017'))
open(os.path.join(davis, 'ImageSets', '2017', 'train.txt'), 'w').write('seqA\nseqB\n')
open(os.path.join(davis, 'ImageSets', '2017', 'val.txt'), 'w').write('seqC\n')


def run(cmd):
    r = subprocess.run(cmd, cwd=STEVE_DIR, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-3000:])
    return r


out_train, out_val = os.path.join(tmp, 'train'), os.path.join(tmp, 'val')
r1 = run([sys.executable, 'prepare_davis.py', '--davis_root', davis, '--split', 'train', '--out', out_train, '--size', '128'])
r2 = run([sys.executable, 'prepare_davis.py', '--davis_root', davis, '--split', 'val', '--out', out_val, '--size', '128'])
check('prepare_davis.py runs for train and val', r1.returncode == 0 and r2.returncode == 0)
meta = json.load(open(os.path.join(out_train, 'meta.json')))
check('train split contains only seqA and seqB', sorted(meta['sequences']) == ['seqA', 'seqB'], str(sorted(meta['sequences'])))
check('frame counts and max object id recorded', meta['num_frames'] == 34 and meta['max_label'] == 2)
lab0 = np.array(Image.open(os.path.join(out_train, 'seqA', '00000000_label.png')))
check('label map is 128x128 with ids {0,1,2} preserved (nearest resize)',
      lab0.shape == (128, 128) and set(np.unique(lab0)) == {0, 1, 2}, str(np.unique(lab0)))
check('images are 128x128 RGB', Image.open(os.path.join(out_train, 'seqA', '00000000_image.png')).size == (128, 128))

# ------------------------------------------------------------------ 3. training data loader (what train.py builds)
from data import GlobVideoDataset  # noqa: E402

ds_tr = GlobVideoDataset(root=os.path.join(out_train, '*'), phase='all', img_size=64, ep_len=3, img_glob='????????_image.png')
ds_va = GlobVideoDataset(root=os.path.join(out_val, '*'), phase='all', img_size=64, ep_len=3, img_glob='????????_image.png')
check('training loader ignores label files and uses every sequence (20//3 + 14//3 = 6 + 4 = 10 episodes)', len(ds_tr) == 10, str(len(ds_tr)))
check('validation loader reads the separate folder (13//3 = 4 episodes)', len(ds_va) == 4, str(len(ds_va)))
check('an episode has shape [3, 3, 64, 64]', tuple(ds_tr[0].shape) == (3, 3, 64, 64))

# ------------------------------------------------------------------ 4. eval_davis.py end to end (random model, CPU)
from steve import STEVE  # noqa: E402

margs = argparse.Namespace(image_size=64, img_channels=3, num_iterations=2, num_slots=15, cnn_hidden_size=64,
                           slot_size=192, mlp_hidden_size=192, num_predictor_blocks=1, num_predictor_heads=4,
                           predictor_dropout=0.0, vocab_size=4096, num_decoder_blocks=8, num_decoder_heads=4,
                           d_model=192, dropout=0.1)
torch.manual_seed(0)
model_path = os.path.join(tmp, 'random_model.pt')
torch.save(STEVE(margs).state_dict(), model_path)
res_dir = os.path.join(tmp, 'results')
r3 = run([sys.executable, 'eval_davis.py', '--model_path', model_path, '--data_path', os.path.join(out_val, '*'),
          '--out_dir', res_dir, '--num_workers', '0', '--batch_size', '2', '--num_best', '1', '--num_worst', '1',
          '--num_random', '1'])
check('eval_davis.py runs end to end', r3.returncode == 0)
if r3.returncode == 0:
    m = json.load(open(os.path.join(res_dir, 'metrics.json')))
    check('13 frames -> 2 episodes of 6 frames (remainder dropped)', m['num_episodes'] == 2, str(m['num_episodes']))
    check('metrics are finite numbers in [-100, 100]',
          all(np.isfinite(m[k]) and -100 <= m[k] <= 100 for k in ('FG-ARI', 'mBO_frame_level', 'mBO_video_level')),
          f"FG-ARI {m['FG-ARI']:.2f}, mBO {m['mBO_frame_level']:.2f}/{m['mBO_video_level']:.2f}")
    samples = os.listdir(os.path.join(res_dir, 'samples'))
    check('sample images were written', len(samples) >= 2, str(samples))
    check('per-episode and per-sequence CSVs written',
          os.path.isfile(os.path.join(res_dir, 'per_episode.csv')) and os.path.isfile(os.path.join(res_dir, 'per_sequence.csv')))

print()
if failures:
    print(f'{len(failures)} check(s) FAILED: {failures}')
    sys.exit(1)
print('All checks passed.')
