import pickle, torch
from PIL import Image
from torchvision.transforms import ToTensor

snap = "DGRM/DGRM/results/cbase64_N64_sigma0/00000-train_N_64-uncond-ddpmpp-edm-gpus1-batch16-fp32-RnEUo/network-snapshot-000001.pkl"
with open(snap, "rb") as f:
    data = pickle.load(f)

model = data["ema"] if "ema" in data else data["net"]
model.eval().cuda()

img = Image.open("DGRM/DGRM/datasets_cifar_subsets/heldout_100/0000.png").convert("RGB")
x = ToTensor()(img).unsqueeze(0).cuda()

with torch.no_grad():
    out = model(x, torch.tensor([0.0]).cuda())  # if this fails, note the error
print(out.shape)
