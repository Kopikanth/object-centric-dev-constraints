"""Evaluate a trained STEVE model on DAVIS-style data prepared with prepare_davis.py.

Reports
  * FG-ARI  (video level, foreground pixels only; same formula as the authors' eval_fgari_video.py)
  * mBO     (mean best overlap; frame level and video level)
and saves a few sample segmentations.

Outputs in --out_dir: metrics.json, per_episode.csv, per_sequence.csv, samples/*.png
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from davis_metrics import fg_ari_episode, make_sample_image, mbo_frame_level, mbo_video_level
from steve import STEVE

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=24)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--ep_len', type=int, default=6)

parser.add_argument('--model_path', required=True, help='best_model.pt written by train.py')
parser.add_argument('--data_path', required=True, help="glob of sequence folders, e.g. '/content/davis/test/*'")
parser.add_argument('--out_dir', default='results/phase2')
parser.add_argument('--num_best', type=int, default=3)
parser.add_argument('--num_worst', type=int, default=3)
parser.add_argument('--num_random', type=int, default=4)

# model hyper-parameters (must match training; defaults are the authors')
parser.add_argument('--num_iterations', type=int, default=2)
parser.add_argument('--num_slots', type=int, default=15)
parser.add_argument('--cnn_hidden_size', type=int, default=64)
parser.add_argument('--slot_size', type=int, default=192)
parser.add_argument('--mlp_hidden_size', type=int, default=192)
parser.add_argument('--num_predictor_blocks', type=int, default=1)
parser.add_argument('--num_predictor_heads', type=int, default=4)
parser.add_argument('--predictor_dropout', type=int, default=0.0)
parser.add_argument('--vocab_size', type=int, default=4096)
parser.add_argument('--num_decoder_blocks', type=int, default=8)
parser.add_argument('--num_decoder_heads', type=int, default=4)
parser.add_argument('--d_model', type=int, default=192)
parser.add_argument('--dropout', type=int, default=0.1)
args = parser.parse_args()

torch.manual_seed(args.seed)
rng = np.random.RandomState(args.seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'


class DavisEvalDataset(Dataset):
    """Non-overlapping episodes of `ep_len` consecutive frames per sequence (a trailing remainder is dropped,
    as in the authors' GlobVideoDatasetWithMasks). Labels are resized with nearest-neighbour."""

    def __init__(self, root, img_size, ep_len):
        self.img_size = img_size
        self.episodes = []  # (sequence name, first frame index, [image paths], [label paths])
        for d in sorted(glob.glob(root)):
            if not os.path.isdir(d):
                continue
            imgs = sorted(glob.glob(os.path.join(d, '????????_image.png')))
            for i in range(0, len(imgs) - ep_len + 1, ep_len):
                chunk = [Path(p) for p in imgs[i:i + ep_len]]
                labs = [p.parent / (p.name.replace('_image.png', '_label.png')) for p in chunk]
                self.episodes.append((Path(d).name, i, chunk, labs))
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.episodes)

    def load_frames_uint8(self, idx):
        return np.stack([np.array(Image.open(p).convert('RGB').resize((self.img_size,) * 2))
                         for p in self.episodes[idx][2]])

    def __getitem__(self, idx):
        _, _, imgs, labs = self.episodes[idx]
        video = torch.stack([self.to_tensor(Image.open(p).convert('RGB').resize((self.img_size,) * 2)) for p in imgs])
        gt = np.stack([np.array(Image.open(p).resize((self.img_size,) * 2, Image.NEAREST)) for p in labs])
        return video, torch.from_numpy(gt.astype(np.int64)), idx


dataset = DavisEvalDataset(args.data_path, args.image_size, args.ep_len)
if len(dataset) == 0:
    raise SystemExit(f'No episodes found with --data_path {args.data_path}')
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

model = STEVE(args)
model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
model = model.to(device).eval()

records = []        # one dict per episode
preds_store = {}    # episode index -> predicted slot map (uint8) for sample images
mbo_frame_all, mbo_video_all = [], []

with torch.no_grad():
    for video, gt, idx in loader:
        _, _, attns = model.encode(video.to(device))              # [B, T, num_slots, 1, H, W]
        pred = attns.argmax(dim=2).squeeze(2).cpu().numpy()      # [B, T, H, W]
        gt = gt.numpy()
        for b in range(pred.shape[0]):
            i = int(idx[b])
            seq, start, _, _ = dataset.episodes[i]
            ari, n_obj = fg_ari_episode(gt[b], pred[b], args.num_slots)
            mf = mbo_frame_level(gt[b], pred[b], args.num_slots)
            mv = mbo_video_level(gt[b], pred[b], args.num_slots)
            mbo_frame_all += mf
            mbo_video_all += mv
            preds_store[i] = pred[b].astype(np.uint8)
            records.append(dict(episode=i, sequence=seq, start_frame=start, n_objects=n_obj,
                                fg_ari=ari, mbo_frame=float(np.mean(mf)) if mf else None,
                                mbo_video=float(np.mean(mv)) if mv else None))
        print(f'processed {len(records)}/{len(dataset)} episodes', flush=True)

# ------------------------------------------------------------------ aggregate
valid = [r for r in records if r['fg_ari'] is not None]
multi = [r for r in valid if r['n_objects'] >= 2]
metrics = {
    'model_path': args.model_path,
    'data_path': args.data_path,
    'image_size': args.image_size,
    'episode_length': args.ep_len,
    'num_sequences': len({r['sequence'] for r in records}),
    'num_episodes': len(records),
    'num_episodes_without_foreground': len(records) - len(valid),
    'FG-ARI': 100 * float(np.mean([r['fg_ari'] for r in valid])),
    'FG-ARI_multi_object_episodes': 100 * float(np.mean([r['fg_ari'] for r in multi])) if multi else None,
    'num_multi_object_episodes': len(multi),
    'mBO_frame_level': 100 * float(np.mean(mbo_frame_all)),
    'num_gt_masks_frame_level': len(mbo_frame_all),
    'mBO_video_level': 100 * float(np.mean(mbo_video_all)),
    'num_gt_masks_video_level': len(mbo_video_all),
}
os.makedirs(args.out_dir, exist_ok=True)
json.dump(metrics, open(os.path.join(args.out_dir, 'metrics.json'), 'w'), indent=1)

with open(os.path.join(args.out_dir, 'per_episode.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    w.writeheader()
    w.writerows(records)

by_seq = defaultdict(list)
for r in records:
    by_seq[r['sequence']].append(r)
with open(os.path.join(args.out_dir, 'per_sequence.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sequence', 'episodes', 'fg_ari', 'mbo_frame', 'mbo_video'])
    for seq, rs in sorted(by_seq.items()):
        def avg(key):
            v = [r[key] for r in rs if r[key] is not None]
            return round(100 * float(np.mean(v)), 3) if v else ''
        w.writerow([seq, len(rs), avg('fg_ari'), avg('mbo_frame'), avg('mbo_video')])

# ------------------------------------------------------------------ sample images
sample_dir = os.path.join(args.out_dir, 'samples')
os.makedirs(sample_dir, exist_ok=True)
ranked = sorted(valid, key=lambda r: r['fg_ari'])
chosen = [('worst', r) for r in ranked[:args.num_worst]] + [('best', r) for r in ranked[::-1][:args.num_best]]
taken = {r['episode'] for _, r in chosen}
rest = [r for r in valid if r['episode'] not in taken]
if rest and args.num_random:
    pick = rng.choice(len(rest), size=min(args.num_random, len(rest)), replace=False)
    chosen += [('random', rest[j]) for j in sorted(pick)]
for tag, r in chosen:
    i = r['episode']
    gt_ep = dataset[i][1].numpy()
    img = make_sample_image(dataset.load_frames_uint8(i), gt_ep, preds_store[i].astype(np.int64),
                            title=f"{r['sequence']} frames {r['start_frame']}-{r['start_frame'] + args.ep_len - 1}"
                                  f"   FG-ARI {100 * r['fg_ari']:.1f}   objects {r['n_objects']}")
    img.save(os.path.join(sample_dir, f"{tag}_{r['sequence']}_f{r['start_frame']:04}.png"))

print(json.dumps(metrics, indent=1))
print(f'saved results to {args.out_dir}')
