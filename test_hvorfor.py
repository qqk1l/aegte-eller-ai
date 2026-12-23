import csv, io, json, os, random, sys
import torch
from torch import nn
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms

P3 = os.path.expanduser("~/P3")
UD = os.path.expanduser("~/spil")
sys.path.insert(0, P3)
from Modellen.Models import GraveXModelV4_BN
MODEL = P3 + "/Modellen/final_v4bn_output"
REAL = P3 + "/data/my_real_vs_ai_dataset/my_real_vs_ai_dataset/real/"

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

def aegte(b):
    with torch.no_grad():
        return torch.sigmoid(model(tf(b).unsqueeze(0))).item() > 0.5

def jpeg(b, q):
    m = io.BytesIO()
    b.save(m, "JPEG", quality=q)
    m.seek(0)
    return Image.open(m).convert("RGB")

def kvadrat(b, zoom=1.0):
    w, h = b.size
    s = min(w, h)
    x, y = (w - s) // 2, int((h - s) * 0.2)
    kant = int(s * (1 - zoom) / 2)
    return b.crop((x + kant, y + kant, x + s - kant, y + s - kant))

def lille(b, metode=Image.LANCZOS):
    return b.resize((256, 256), metode)

def vis(tekst, billeder):
    print(f"{tekst:<42} {sum(aegte(b) for b in billeder)} ud af {len(billeder)} kaldt aegte")

mappe = UD + "/aegte_original/"
px = [ImageOps.exif_transpose(Image.open(mappe + f)).convert("RGB")
      for f in sorted(os.listdir(mappe)) if f.startswith("pexels")]
print("--- PEXELS")
vis("Som i spillet (kvalitet 75)", [jpeg(lille(kvadrat(b)), 75) for b in px])
vis("Uden komprimering", [lille(kvadrat(b)) for b in px])
vis("Hoej kvalitet (95)", [jpeg(lille(kvadrat(b)), 95) for b in px])
vis("Anden formindskning (bilinear)", [jpeg(lille(kvadrat(b), Image.BILINEAR), 75) for b in px])
vis("Lidt sloeret", [jpeg(lille(kvadrat(b)).filter(ImageFilter.GaussianBlur(1)), 75) for b in px])
vis("Zoomet ind paa ansigtet", [jpeg(lille(kvadrat(b, 0.7)), 75) for b in px])

with open(P3 + "/data/final_test_labels.csv") as f:
    navne = [r["filename"] for r in csv.DictReader(f) if r["label"] == "1"]
random.seed(1)
te = [Image.open(REAL + x).convert("RGB") for x in random.sample(navne, 100)]
print("--- AEGTE BILLEDER FRA TESTSAETTET")
vis("Uaendret", te)
vis("Gemt igen (kvalitet 75)", [jpeg(b, 75) for b in te])
vis("Lidt sloeret", [b.filter(ImageFilter.GaussianBlur(1)) for b in te])

print("--- BILLEDERNE I SPILLET")
with open(UD + "/kilder.csv") as f:
    r = list(csv.DictReader(f))
ai = [x for x in r if x["aegte"] == "False"]
print(f"AI-billeder modellen gaetter rigtigt: {sum(float(x['chance_aegte']) <= 0.5 for x in ai)} ud af {len(ai)}")
print("FAERDIG")
