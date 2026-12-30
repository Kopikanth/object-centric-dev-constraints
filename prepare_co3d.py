"""Convert a standard CO3D category/sequence tree to STEVE image/label folders.

Expected input layout per category/instance:
  <root>/<category>/<instance>/images/*.(jpg|png)
  <root>/<category>/<instance>/masks/<matching-stem>.png
CO3D release layouts vary; use --images_subdir / --masks_subdir to adapt paths.
Masks are treated as one foreground object per instance.
"""
import argparse
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--co3d_root', required=True)
p.add_argument('--out', required=True)
p.add_argument('--student_index', required=True, type=int)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--instances_per_category', type=int, default=100)
p.add_argument('--train_per_category', type=int, default=80)
p.add_argument('--size', type=int, default=128)
p.add_argument('--images_subdir', default='images')
p.add_argument('--masks_subdir', default='masks')
a = p.parse_args()
if a.student_index < 1:
    raise SystemExit('--student_index must be a positive integer')
if not 0 < a.train_per_category < a.instances_per_category:
    raise SystemExit('train_per_category must be between 1 and instances_per_category-1')
cats = sorted(d for d in os.listdir(a.co3d_root) if os.path.isdir(os.path.join(a.co3d_root, d)))
if len(cats) < 20:
    raise SystemExit(f'Expected at least 20 category folders; found {len(cats)}')
chosen = cats[:10] if a.student_index % 2 else cats[10:20]
rng = random.Random(a.seed)
meta = {'student_index_parity': 'odd' if a.student_index % 2 else 'even', 'categories': chosen,
        'seed': a.seed, 'instances_per_category': a.instances_per_category,
        'train_per_category': a.train_per_category, 'sequences': {}}

for category in chosen:
    catdir = os.path.join(a.co3d_root, category)
    instances = sorted(d for d in os.listdir(catdir) if os.path.isdir(os.path.join(catdir, d)))
    if len(instances) < a.instances_per_category:
        raise SystemExit(f'{category}: found {len(instances)} instances, need {a.instances_per_category}')
    sampled = rng.sample(instances, a.instances_per_category)
    split_map = [('train', sampled[:a.train_per_category]), ('test', sampled[a.train_per_category:])]
    for split, chosen_instances in split_map:
        for instance in chosen_instances:
            idir = os.path.join(catdir, instance)
            image_dir, mask_dir = os.path.join(idir, a.images_subdir), os.path.join(idir, a.masks_subdir)
            frames = sorted(glob.glob(os.path.join(image_dir, '*.jpg')) + glob.glob(os.path.join(image_dir, '*.png')))
            if not frames:
                raise SystemExit(f'No frames found in {image_dir}')
            out_seq = os.path.join(a.out, split, f'{category}__{instance}')
            os.makedirs(out_seq, exist_ok=True)
            max_label = 0
            for i, frame in enumerate(frames):
                stem = Path(frame).stem
                mask_path = os.path.join(mask_dir, stem + '.png')
                if not os.path.isfile(mask_path):
                    raise SystemExit(f'Missing mask {mask_path}')
                Image.open(frame).convert('RGB').resize((a.size, a.size), Image.Resampling.BICUBIC).save(
                    os.path.join(out_seq, f'{i:08d}_image.png'))
                mask = np.array(Image.open(mask_path).convert('L').resize((a.size, a.size), Image.Resampling.NEAREST))
                label = (mask >= 128).astype(np.uint8)
                max_label = max(max_label, int(label.max()))
                Image.fromarray(label).save(os.path.join(out_seq, f'{i:08d}_label.png'))
            meta['sequences'][f'{split}/{category}__{instance}'] = {'split': split, 'category': category,
                                                                       'frames': len(frames), 'max_label': max_label}
for split in ('train', 'test'):
    os.makedirs(os.path.join(a.out, split), exist_ok=True)
with open(os.path.join(a.out, 'meta.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Prepared {len(chosen)} categories, {a.instances_per_category} videos/category; train/test "
      f"{a.train_per_category}/{a.instances_per_category-a.train_per_category} per category.")
print('Categories:', ', '.join(chosen))

