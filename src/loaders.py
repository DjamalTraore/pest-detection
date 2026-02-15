# =========================================================
# 📦 loaders.py - Création des DataLoaders PyTorch
# =========================================================

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# -----------------------------
# 1️⃣ Chemins robustes
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "processed", "tomato")

train_dir = os.path.join(DATA_DIR, "train")
val_dir   = os.path.join(DATA_DIR, "val")
test_dir  = os.path.join(DATA_DIR, "test")

# -----------------------------
# 2️⃣ Vérification des dossiers
# -----------------------------
for path in [train_dir, val_dir, test_dir]:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"❌ Dossier introuvable : {path}")

# -----------------------------
# 3️⃣ Paramètres
# -----------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2

# -----------------------------
# 4️⃣ Transformations
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# 5️⃣ Datasets
# -----------------------------
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
val_dataset   = datasets.ImageFolder(val_dir, transform=transform)
test_dataset  = datasets.ImageFolder(test_dir, transform=transform)

# -----------------------------
# 6️⃣ DataLoaders
# -----------------------------
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# -----------------------------
# 7️⃣ Vérification
# -----------------------------
print("DataLoaders créés avec succès")
print("Classes détectées :", train_dataset.classes)
print("Mapping classe -> index :", train_dataset.class_to_idx)

print("\nTaille des datasets :")
print("Train =", len(train_dataset))
print("Validation =", len(val_dataset))
print("Test =", len(test_dataset))

images, labels = next(iter(train_loader))
print("\nForme batch images :", images.shape)
print("Forme batch labels :", labels.shape)
