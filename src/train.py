# =========================================================
# 🚀 train.py - Entraînement du modèle CNN
# =========================================================

import torch
import torch.nn as nn
import torch.optim as optim
from loaders import train_loader, val_loader
from model import get_model

# -----------------------------
# 1️⃣ Configuration device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilisé :", device)

# -----------------------------
# 2️⃣ Définition du modèle
# -----------------------------
num_classes = len(train_loader.dataset.classes)  # healthy / diseased
model = get_model(num_classes).to(device)

# -----------------------------
# 3️⃣ Fonction de perte et optimiseur
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# -----------------------------
# 4️⃣ Boucle d'entraînement
# -----------------------------
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    train_loss = running_loss / total
    train_acc = 100. * correct / total

    # -------- Validation --------
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    val_loss /= val_total
    val_acc = 100. * val_correct / val_total

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

# -----------------------------
# 5️⃣ Sauvegarde du modèle
# -----------------------------
torch.save(model.state_dict(), "model.pth")
print("\n✅ Modèle entraîné et sauvegardé dans model.pth")
