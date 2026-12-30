import argparse
import glob
import json
import os
import random
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

parser = argparse.ArgumentParser(description='Create a conditioned copy of a STEVE image/label dataset.')
parser.add_argument('--src', required=True, help='Glob of source sequence folders')
parser.add_argument('--out', required=True)
parser.add_argument('--blur_radius', type=float, default=0.0, help='Gaussian blur radius in stored-image pixels')
parser.add_argument('--grayscale', action='store_true', help='shorthand for --color_strength 0')
parser.add_argument('--color_strength', type=float, default=1.0,
                    help='0=grayscale, 1=original color, intermediate values blend gradually')
args = parser.parse_args()
if args.blur_radius < 0:
    raise SystemExit('--blur_radius must be non-negative')
if not 0.0 <= args.color_strength <= 1.0:
    raise SystemExit('--color_strength must be between 0 and 1')
if args.grayscale:
    args.color_strength = 0.0

seqs = sorted(p for p in glob.glob(args.src) if os.path.isdir(p))
if not seqs:
    raise SystemExit(f'No sequence folders matched {args.src!r}')
os.makedirs(args.out, exist_ok=True)
meta = {'condition': {'blur_radius': args.blur_radius, 'color_strength': args.color_strength}, 'sequences': {}}
for src in seqs:
    name = Path(src).name
    dst = os.path.join(args.out, name)
    os.makedirs(dst, exist_ok=True)
    images = sorted(glob.glob(os.path.join(src, '*_image.png')))
    if not images:
        raise SystemExit(f'No *_image.png frames in {src}')
    max_label, copied = 0, 0
    for image_path in images:
        image = Image.open(image_path).convert('RGB')
        if args.blur_radius:
            image = image.filter(ImageFilter.GaussianBlur(args.blur_radius))
        if args.color_strength < 1.0:
            gray = ImageOps.grayscale(image).convert('RGB')
            image = Image.blend(gray, image, args.color_strength)
        image.save(os.path.join(dst, os.path.basename(image_path)))
        label_path = image_path.replace('_image.png', '_label.png')
        if os.path.isfile(label_path):
            label = Image.open(label_path).convert('L')
            max_label = max(max_label, int(label.getextrema()[1]))
            label.save(os.path.join(dst, os.path.basename(label_path)))
        copied += 1
    meta['sequences'][name] = {'frames': copied, 'max_label': max_label}
meta.update(num_sequences=len(seqs), num_frames=sum(v['frames'] for v in meta['sequences'].values()))
with open(os.path.join(args.out, 'meta.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Created {meta['num_sequences']} sequences / {meta['num_frames']} frames at {args.out}")
print(json.dumps(meta['condition']))
