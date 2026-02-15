# =========================================================
# 🔍 predict.py - Prédiction sur une image unique
# =========================================================

import sys
import torch
from PIL import Image
from torchvision import transforms
from model import get_model
from loaders import train_loader  # juste pour récupérer les classes

# -----------------------------
# 1️⃣ Vérification argument
# -----------------------------
if len(sys.argv) != 2:
    print("Usage: python predict.py <chemin_image>")
    exit(1)

image_path = sys.argv[1]

# -----------------------------
# 2️⃣ Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 3️⃣ Chargement du modèle
# -----------------------------
num_classes = len(train_loader.dataset.classes)
class_names = train_loader.dataset.classes

model = get_model(num_classes).to(device)
try:
    model.load_state_dict(torch.load("model.pth", map_location=device))
    print("✅ Modèle chargé depuis model.pth")
except FileNotFoundError:
    print("❌ model.pth introuvable. Entraînez le modèle d'abord.")
    exit(1)

model.eval()

# -----------------------------
# 4️⃣ Préprocessing de l'image
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

image = Image.open(image_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

# -----------------------------
# 5️⃣ Prédiction
# -----------------------------
with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

predicted_class = class_names[predicted.item()]
confidence = confidence.item() * 100

print("\n Image :", image_path)
print("Prédiction :", predicted_class)
print(f"Confiance : {confidence:.2f}%")
