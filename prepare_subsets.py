# prepare_subsets.py
# Usage: python prepare_subsets.py --outdir ./datasets_cifar_subsets --sizes 100 1000 10000 1000000 100000000
import argparse
import os
import random
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToPILImage
from pathlib import Path
import math
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("--outdir", required=True)
parser.add_argument("--sizes", type=int, nargs="+", required=True)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

random.seed(args.seed)

root = args.outdir
Path(root).mkdir(parents=True, exist_ok=True)

# Load CIFAR10 (torchvision will download to ~/.cache if needed)
ds = CIFAR10(root="./cifar-data", train=True, download=True)
to_pil = ToPILImage()

# Prepare 100 held-out test images from CIFAR test split
test_ds = CIFAR10(root="./cifar-data", train=False, download=True)
heldout_dir = Path(root) / "heldout_100"
if heldout_dir.exists():
    shutil.rmtree(heldout_dir)
heldout_dir.mkdir(parents=True)
for i in range(100):
    img, label = test_ds[i]
    img.save(heldout_dir / f"{i:04d}.png")

# Convert training images to PIL list
images = []
for i in range(len(ds)):
    img, lbl = ds[i]
    images.append((img, lbl))
num_available = len(images)
print(f"Available training images: {num_available}")

for N in args.sizes:
    out = Path(root) / f"train_N_{N}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # If N <= available images: sample without replacement
    if N <= num_available:
        sel = random.sample(range(num_available), N)
    else:
        # Upsample by repeating random picks (warn user)
        sel = [i % num_available for i in range(N)]
        random.shuffle(sel)
    for idx, i in enumerate(sel):
        img, lbl = images[i]
        img.save(out / f"{idx:08d}.png")
    print(f"Created dataset folder {out} with {N} images (note: repeated if N>{num_available})")
