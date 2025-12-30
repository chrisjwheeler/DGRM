# evaluate_and_plot.py
# Run from repo root:
# python evaluate_and_plot.py \
#   --results_dir ./results \
#   --heldout_dir ./datasets_cifar_subsets/heldout_100 \
#   --out loss_vs_invN.png \
#   --csv_out results_summary.csv \
#   --fixed_sigma 0.0

import argparse
from pathlib import Path
import re
import pickle
import math

import torch
from PIL import Image
from torchvision.transforms import ToTensor
import pandas as pd
import matplotlib.pyplot as plt

from training.loss import AmbientHighNoise_EDMLowNoise_Loss

# ------------------ args ------------------
parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", required=True)
parser.add_argument("--heldout_dir", required=True)
parser.add_argument("--out", default="loss_vs_invN.png")
parser.add_argument("--csv_out", default="results_summary.csv")
parser.add_argument("--fixed_sigma", type=float, default=0.0)
parser.add_argument("--max_images", type=int, default=100)
parser.add_argument("--device", type=str, default=None)
args = parser.parse_args()

# ------------------ setup ------------------
device = torch.device(
    args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Using device:", device)

heldout = sorted(Path(args.heldout_dir).glob("*.png"))[:args.max_images]
if len(heldout) == 0:
    raise RuntimeError("No heldout images found")

to_tensor = ToTensor()
loss_fn = AmbientHighNoise_EDMLowNoise_Loss()

records = []

# ------------------ helpers ------------------
def find_latest_snapshot(run_dir: Path):
    snaps = list(run_dir.rglob("network-snapshot-*.pkl"))
    if not snaps:
        return None

    def idx(p):
        m = re.search(r"network-snapshot-(\d+)\.pkl", p.name)
        return int(m.group(1)) if m else -1

    return sorted(snaps, key=idx)[-1]

# ------------------ main loop ------------------
for run_dir in sorted(Path(args.results_dir).iterdir()):
    if not run_dir.is_dir():
        continue

    snap = find_latest_snapshot(run_dir)
    if snap is None:
        print(f"No snapshot found under {run_dir}, skipping")
        continue

    print("Loading:", snap)
    with open(snap, "rb") as f:
        data = pickle.load(f)

    # Extract model
    if "ema" in data:
        model = data["ema"]
    elif "net" in data:
        model = data["net"]
    else:
        raise RuntimeError(f"No model found in snapshot {snap}")

    model.eval().to(device)

    # Load heldout images
    imgs = torch.cat(
        [to_tensor(Image.open(p).convert("RGB")).unsqueeze(0) for p in heldout],
        dim=0,
    ).to(device)

    nature_noise = torch.zeros_like(imgs)

    # ---- evaluate loss (ONLY AmbientHighNoise_EDMLowNoise_Loss) ----
    with torch.no_grad():
        loss = loss_fn(
            model,
            imgs,
            labels=None,
            nature_noise=nature_noise,
            current_sigma=0.0,
            fixed_sigma=args.fixed_sigma,
        )
        test_loss = float(loss.mean().cpu())

    # Extract dataset size from run name
    m = re.search(r"_N(\d+)", run_dir.name)
    N = int(m.group(1)) if m else math.nan

    print(f"{run_dir.name}: loss={test_loss:.6e}, N={N}")
    records.append(
        {
            "run": str(run_dir),
            "snapshot": str(snap),
            "N": N,
            "test_loss": test_loss,
        }
    )

# ------------------ save outputs ------------------
df = pd.DataFrame(records)
df.to_csv(args.csv_out, index=False)
print("Saved CSV:", args.csv_out)

df = df.dropna(subset=["N"])
df["invN"] = 1.0 / df["N"]

plt.figure(figsize=(6, 4))
plt.scatter(df["invN"], df["test_loss"])
plt.xscale("log")
plt.xlabel("1 / N")
plt.ylabel(f"Test loss (fixed_sigma={args.fixed_sigma})")
plt.title("Test loss vs 1/N")
plt.grid(True)
plt.tight_layout()
plt.savefig(args.out, dpi=200)
print("Saved plot:", args.out)
