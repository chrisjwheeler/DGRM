# evaluate_and_plot.py
# Usage: python evaluate_and_plot.py --results_dir ./results --datasets_dir ./datasets_cifar_subsets --heldout_dir ./datasets_cifar_subsets/heldout_100 --out plot.png

import argparse
import torch
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import glob
from PIL import Image
from torchvision.transforms import ToTensor
import training.loss as loss_mod  # repo's loss module
import pickle
import os
import math
import csv
import re
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", required=True)
parser.add_argument("--heldout_dir", required=True)
parser.add_argument("--out", default="loss_vs_invN.png")
parser.add_argument("--csv_out", default="results_summary.csv")
args = parser.parse_args()

heldout = list(sorted(Path(args.heldout_dir).glob("*.png")))
if len(heldout) < 1:
    raise RuntimeError("No heldout images found")

to_tensor = ToTensor()

records = []

for run_dir in sorted(Path(args.results_dir).iterdir()):
    if not run_dir.is_dir():
        continue
    # find latest network snapshot (highest number)
    # search recursively for any network-snapshot-*.pkl under this run_dir (handles extra nesting)
    snaps = sorted(run_dir.rglob("network-snapshot-*.pkl"), key=lambda p: str(p))
    if len(snaps) == 0:
        print(f"No snapshots under {run_dir}, skipping")
        continue

    # choose snapshot with largest numeric index: parse 'network-snapshot-######.pkl'

    def snap_index(p):
        m = re.search(r"network-snapshot-(\d+)\.pkl", p.name)
        return int(m.group(1)) if m else -1
    snaps = sorted(snaps, key=lambda p: snap_index(p))
    snap = snaps[-1]
    print("Loading", snap)
    with open(snap, "rb") as f:
        data = pickle.load(f)
    # repo stores 'ema' or 'net' inside snapshot depending on how saved
    model = None
    if 'ema' in data:
        model = data['ema']
    elif 'net' in data:
        model = data['net']
    else:
        # sometimes snapshot stores other keys
        for k in data:
            if hasattr(data[k], 'eval'):
                model = data[k]
                break
    if model is None:
        print("Could not find model in snapshot", snap)
        continue
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Build loss function object if present in snapshot else fallback to MSE on predicted x0
    if 'loss_fn' in data:
        loss_fn = data['loss_fn']
    else:
        # fallback: call model on images with sigma=0 and compute MSE between prediction and x_true
        loss_fn = None

    # Load heldout images into tensor
    imgs = []
    for p in heldout[:100]:
        im = Image.open(p).convert("RGB")
        t = to_tensor(im).unsqueeze(0)  # [1,C,H,W], float 0..1
        imgs.append(t)
    imgs = torch.cat(imgs, dim=0).to(device)

    # compute loss with sigma=0
    with torch.no_grad():
        if loss_fn is not None:
            # If snapshot's loss_fn is a torch module or callable that expects (net, x, labels, sigma, current_sigma) or similar,
            # constructing the exact call signature is tricky. Try common approach: loss_fn(model, imgs, sigma=0)
            try:
                test_loss = float(loss_fn(model, imgs, sigma=0).mean().cpu())
            except Exception as e:
                print("loss_fn call failed:", e)
                # fallback to MSE on model output: attempt to call model(imgs, sigma=0)
                try:
                    pred = model(imgs, torch.tensor([0.0]).cuda())
                    # if model returns x0_pred or similar; compute MSE
                    # Ensure shapes match
                    test_loss = float(((pred - imgs) ** 2).mean().cpu())
                except Exception as e2:
                    print("fallback model call failed:", e2)
                    continue
        else:
            # fallback MSE path
            try:
                pred = model(imgs, torch.tensor([0.0]).cuda())
                test_loss = float(((pred - imgs) ** 2).mean().cpu())
            except Exception as e:
                print("Error calling model fallback:", e)
                continue

    # extract dataset size from run_dir name if possible (expects train_N_<N> in dataset used)
    # otherwise user should record N in run name
    name = run_dir.name
    # try to parse N from name, e.g. "..._N1000000_..."
    import re
    m = re.search(r"_N(\d+)", name)
    if m:
        N = int(m.group(1))
    else:
        # try to read metadata file or stats.jsonl for dataset size
        N = None

    records.append(dict(run=str(run_dir), N=N if N is not None else math.nan, test_loss=test_loss))

# Save CSV
df = pd.DataFrame(records)
df.to_csv(args.csv_out, index=False)
print("Saved", args.csv_out)

# Plot test_loss vs 1/N (ignore nan N)
df2 = df.dropna(subset=["N"])
df2["invN"] = 1.0 / df2["N"]
plt.figure(figsize=(6,4))
plt.scatter(df2["invN"], df2["test_loss"])
plt.xscale("log")
plt.xlabel("1/N (log scale)")
plt.ylabel("Test loss (sigma=0)")
plt.title("Test loss vs 1/N")
plt.grid(True)
plt.savefig(args.out, dpi=200)
print("Saved plot to", args.out)
