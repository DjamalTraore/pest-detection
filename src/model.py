# =========================================================
# 🔹 model.py - Définition du modèle CNN
# =========================================================

import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def get_model(num_classes):
    """
    Retourne un modèle ResNet18 prêt à l'entraînement
    """
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# -----------------------------
# Test simple du modèle
# -----------------------------
if __name__ == "__main__":
    num_classes = 2  # healthy / diseased
    model = get_model(num_classes)
    print("Modèle ResNet18 chargé avec succès !")
