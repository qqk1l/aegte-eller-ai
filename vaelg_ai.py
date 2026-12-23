import csv, json, os, random, shutil, sys
import torch
from torch import nn
from PIL import Image
from torchvision import transforms

P3 = os.path.expanduser("~/P3")
UD = os.path.expanduser("~/spil")
sys.path.insert(0, P3)
from Modellen.Models import GraveXModelV4_BN

BILLEDER = P3 + "/data/my_real_vs_ai_dataset/my_real_vs_ai_dataset"
MODEL = P3 + "/Modellen/final_v4bn_output"

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5103, 0.4205, 0.3812], [0.2764, 0.2515, 0.2533]),
])

with open(MODEL + "/final_v4bn_test_resultater.json") as f:
    p = json.load(f)["hyperparametre"]
model = GraveXModelV4_BN(3, p["hidden_units"], 1)
model.eval()
with torch.no_grad():
    n = model.layer_stack(torch.zeros(1, 3, 256, 256)).numel()
model.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(p["dropout"]), nn.Linear(n, 1))
model.load_state_dict(torch.load(MODEL + "/V4BN_final.pth", map_location="cpu"))
model.eval()

def sti(navn, label):
    return os.path.join(BILLEDER, "real" if label == 1 else "ai_images", navn)

def chance_aegte(fil):
    x = tf(Image.open(fil).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()

with open(P3 + "/data/final_test_labels.csv") as f:
    test = [(r["filename"], int(r["label"])) for r in csv.DictReader(f)]
random.seed(42)

proeve = random.sample(test, 200)
ok = sum((chance_aegte(sti(n, l)) > 0.5) == (l == 1) for n, l in proeve)
print(f"KONTROL: {ok} ud af 200 rigtige")

ai = [n for n, l in test if l == 0 and "man_SD" in n]
print(f"AI-billeder at vaelge imellem: {len(ai)}")
valgt = random.sample(ai, 40)
ark = Image.new("RGB", (8 * 160, 5 * 160))
with open(UD + "/ai_svar.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["nr", "filename", "chance_aegte"])
    for i, navn in enumerate(valgt):
        c = chance_aegte(sti(navn, 0))
        w.writerow([i + 1, navn, round(c, 4)])
        shutil.copy(sti(navn, 0), f"{UD}/ai/{i + 1:02d}.jpg")
        lille = Image.open(sti(navn, 0)).convert("RGB").resize((160, 160))
        ark.paste(lille, (i % 8 * 160, i // 8 * 160))
ark.save(UD + "/ai_oversigt.png")
print("FAERDIG")
