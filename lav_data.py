import csv, json, os, random, shutil, sys
import torch
from torch import nn
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

P3 = os.path.expanduser("~/P3")
UD = os.path.expanduser("~/spil")
sys.path.insert(0, P3)
from Modellen.Models import GraveXModelV4_BN

MODEL = P3 + "/Modellen/final_v4bn_output"
AI_VALGT = [1, 2, 3, 5, 7, 9, 10, 13, 15, 18, 22, 25, 27, 33, 40]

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

def chance_aegte(fil):
    x = tf(Image.open(fil).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()

# 1) Beskaer de aegte billeder til 256x256
shutil.rmtree(UD + "/aegte", ignore_errors=True)
os.makedirs(UD + "/aegte")
filer = sorted(f for f in os.listdir(UD + "/aegte_original")
               if f.startswith("pexels") and f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
print(f"Aegte billeder fundet: {len(filer)}")
alle = []
for i, navn in enumerate(filer, 1):
    b = ImageOps.exif_transpose(Image.open(f"{UD}/aegte_original/{navn}")).convert("RGB")
    w, h = b.size
    s = min(w, h)
    x, y = (w - s) // 2, int((h - s) * 0.2)
    b = b.crop((x, y, x + s, y + s)).resize((256, 256), Image.LANCZOS)
    fil = f"{UD}/aegte/{i:02d}.jpg"
    b.save(fil, quality=75)
    alle.append({"fra": fil, "aegte": True, "kilde": navn})
for i in AI_VALGT:
    alle.append({"fra": f"{UD}/ai/{i:02d}.jpg", "aegte": False, "kilde": f"ai/{i:02d}.jpg"})

# 2) Modellens svar
for b in alle:
    b["chance"] = round(chance_aegte(b["fra"]), 4)
for navn, svar in [("aegte", True), ("AI", False)]:
    g = [b for b in alle if b["aegte"] == svar]
    print(f"Modellen: {sum((b['chance'] > 0.5) == svar for b in g)} ud af {len(g)} {navn} rigtige")

# 3) Oversigt over de aegte billeder
aegte = [b for b in alle if b["aegte"]]
ark = Image.new("RGB", (5 * 200, ((len(aegte) + 4) // 5) * 220), "white")
d = ImageDraw.Draw(ark)
for i, b in enumerate(aegte):
    x, y = i % 5 * 200, i // 5 * 220
    ark.paste(Image.open(b["fra"]).resize((200, 200)), (x, y))
    d.text((x + 5, y + 204), f"nr {i + 1}   chance aegte: {b['chance']:.2f}", fill="black")
ark.save(UD + "/aegte_oversigt.png")

# 4) Bland dem, og giv neutrale navne, saa filnavnet ikke afsloerer svaret
random.seed(7)
random.shuffle(alle)
shutil.rmtree(UD + "/web", ignore_errors=True)
os.makedirs(UD + "/web/billeder")
data = []
for i, b in enumerate(alle, 1):
    shutil.copy(b["fra"], f"{UD}/web/billeder/{i:02d}.jpg")
    data.append({"fil": f"billeder/{i:02d}.jpg", "aegte": b["aegte"], "chance": b["chance"]})
with open(UD + "/web/data.js", "w") as f:
    f.write("const BILLEDER = " + json.dumps(data, indent=1) + ";\n")
with open(UD + "/kilder.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fil", "aegte", "chance_aegte", "kilde"])
    for i, b in enumerate(alle, 1):
        w.writerow([f"{i:02d}.jpg", b["aegte"], b["chance"], b["kilde"]])
print("FAERDIG")
