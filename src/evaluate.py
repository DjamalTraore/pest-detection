# =========================================================
# 🧪 evaluate.py - Évaluation du modèle CNN
# =========================================================

import torch
from loaders import val_loader, test_loader
from model import get_model

# -----------------------------
# 1️⃣ Configuration device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilisé :", device)

# -----------------------------
# 2️⃣ Chargement du modèle
# -----------------------------
num_classes = len(val_loader.dataset.classes)
model = get_model(num_classes).to(device)

try:
    model.load_state_dict(torch.load("model.pth", map_location=device))
    print("✅ Modèle chargé depuis model.pth")
except FileNotFoundError:
    print("❌ model.pth introuvable. Entraînez le modèle d'abord.")
    exit(1)

model.eval()

# -----------------------------
# 3️⃣ Fonction d'évaluation
# -----------------------------
def evaluate(loader, dataset_name="Dataset"):
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    acc = 100. * correct / total
    print(f"{dataset_name} Accuracy : {acc:.2f}% ({correct}/{total})")

# -----------------------------
# 4️⃣ Évaluation
# -----------------------------
evaluate(val_loader, "Validation")
evaluate(test_loader, "Test")
