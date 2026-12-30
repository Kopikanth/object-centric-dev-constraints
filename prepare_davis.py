"""Convert DAVIS 2017 (unsupervised) into the folder format used by the STEVE code.

Output, one folder per sequence:
    <out>/<sequence>/00000000_image.png      RGB frame, resized to --size x --size
    <out>/<sequence>/00000000_label.png      (only with annotations) uint8 label map,
                                             0 = background, k = k-th ground-truth object
    <out>/meta.json                          counts and the maximum object id

`train.py` reads only '????????_image.png', so label files may stay in the same folder.

Examples
    python prepare_davis.py --davis_root /content/DAVIS_unsup --split train --out /content/davis/train
    python prepare_davis.py --davis_root /content/DAVIS_unsup --split val   --out /content/davis/val
    python prepare_davis.py --davis_root /content/DAVIS_testdev --split test-dev --out /content/davis/testdev --no_labels
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

# DAVIS 2017 val sequences; only used if the zip has no ImageSets/*/{train,val}.txt (a warning is printed).
DAVIS17_VAL = [
    'bike-packing', 'blackswan', 'bmx-trees', 'breakdance', 'camel', 'car-roundabout', 'car-shadow', 'cows',
    'dance-twirl', 'dog', 'dogs-jump', 'drift-chicane', 'drift-straight', 'goat', 'gold-fish', 'horsejump-high',
    'india', 'judo', 'kite-surf', 'lab-coat', 'libby', 'loading', 'mbike-trick', 'motocross-jump',
    'paragliding-launch', 'parkour', 'pigs', 'scooter-black', 'shooting', 'soapbox']

parser = argparse.ArgumentParser()
parser.add_argument('--davis_root', required=True, help='folder where the DAVIS zip was extracted')
parser.add_argument('--split', default='train', choices=['train', 'val', 'test-dev', 'all'])
parser.add_argument('--seq_list', default='', help='text file with one sequence name per line (overrides --split)')
parser.add_argument('--out', required=True)
parser.add_argument('--size', type=int, default=128, help='stored resolution (the model resizes to 64 later)')
parser.add_argument('--img_dir', default='', help='override: folder containing one sub-folder of frames per sequence')
parser.add_argument('--ann_dir', default='', help='override: folder containing one sub-folder of annotations per sequence')
parser.add_argument('--no_labels', action='store_true', help='images only (e.g. Test-Dev, whose masks are not public)')
parser.add_argument('--max_seqs', type=int, default=0, help='only process the first N sequences (smoke tests)')
parser.add_argument('--ep_len_train', type=int, default=3)
parser.add_argument('--ep_len_eval', type=int, default=6)
args = parser.parse_args()


def first_match(root, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(root, '**', pat), recursive=True))
        hits = [h for h in hits if os.path.isdir(h)]
        if hits:
            return hits[0]
    return ''


img_dir = args.img_dir or first_match(args.davis_root, ['JPEGImages/480p'])
if not img_dir:
    raise SystemExit(f'Could not find JPEGImages/480p under {args.davis_root}. Pass --img_dir explicitly.')
ann_dir = ''
if not args.no_labels:
    ann_dir = args.ann_dir or first_match(args.davis_root, ['Annotations_unsupervised/480p', 'Annotations/480p'])
    if not ann_dir:
        raise SystemExit(f'Could not find annotations under {args.davis_root}. Pass --ann_dir, or --no_labels.')
print('frames     :', img_dir)
print('annotations:', ann_dir or '(none)')

all_seqs = sorted(d for d in os.listdir(img_dir) if os.path.isdir(os.path.join(img_dir, d)))

# ---- choose sequences
if args.seq_list:
    seqs = [l.strip() for l in open(args.seq_list) if l.strip()]
elif args.split in ('train', 'val'):
    lists = sorted(glob.glob(os.path.join(args.davis_root, '**', 'ImageSets', '*', f'{args.split}.txt'), recursive=True))
    if lists:
        print('split list :', lists[0])
        seqs = [l.strip() for l in open(lists[0]) if l.strip()]
    else:
        print('WARNING: no ImageSets/*/%s.txt found; falling back to the built-in DAVIS-2017 val list.' % args.split)
        seqs = [s for s in all_seqs if (s in DAVIS17_VAL) == (args.split == 'val')]
else:  # test-dev or all
    seqs = all_seqs
missing = [s for s in seqs if s not in all_seqs]
if missing:
    raise SystemExit(f'Sequences not found in {img_dir}: {missing}')
seqs = sorted(seqs)
if args.max_seqs:
    seqs = seqs[:args.max_seqs]
print(f'{len(seqs)} sequences -> {args.out}')

os.makedirs(args.out, exist_ok=True)
meta = {'size': args.size, 'sequences': {}}
max_label = 0
total_frames = 0
for seq in seqs:
    frames = sorted(glob.glob(os.path.join(img_dir, seq, '*.jpg')) + glob.glob(os.path.join(img_dir, seq, '*.png')))
    if not frames:
        raise SystemExit(f'No frames found for {seq}')
    out_seq = os.path.join(args.out, seq)
    os.makedirs(out_seq, exist_ok=True)
    seq_max = 0
    for t, fpath in enumerate(frames):
        Image.open(fpath).convert('RGB').resize((args.size, args.size), Image.BICUBIC).save(
            os.path.join(out_seq, f'{t:08}_image.png'))
        if ann_dir:
            stem = os.path.splitext(os.path.basename(fpath))[0]
            apath = os.path.join(ann_dir, seq, stem + '.png')
            if not os.path.isfile(apath):
                raise SystemExit(f'Missing annotation {apath}')
            ann = Image.open(apath)
            if ann.mode not in ('P', 'L'):
                raise SystemExit(f'{apath} has mode {ann.mode}; expected a palette image whose pixel values are object ids')
            lab = np.array(ann).astype(np.uint8)
            seq_max = max(seq_max, int(lab.max()))
            Image.fromarray(lab).resize((args.size, args.size), Image.NEAREST).save(
                os.path.join(out_seq, f'{t:08}_label.png'))
    meta['sequences'][seq] = {'frames': len(frames), 'max_label': seq_max}
    max_label = max(max_label, seq_max)
    total_frames += len(frames)

meta.update(num_sequences=len(seqs), num_frames=total_frames, max_label=max_label)
json.dump(meta, open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)

train_eps = sum(m['frames'] // args.ep_len_train for m in meta['sequences'].values())
eval_eps = sum(m['frames'] // args.ep_len_eval for m in meta['sequences'].values())
print(f'done: {len(seqs)} sequences, {total_frames} frames, max object id {max_label}')
print(f'episodes of {args.ep_len_train} frames (training): {train_eps}  -> steps per epoch at batch 24: {train_eps // 24}')
print(f'episodes of {args.ep_len_eval} frames (evaluation): {eval_eps}')
