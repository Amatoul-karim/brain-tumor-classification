import torch
import torch.nn as nn
from torchvision import models

def build_model(num_classes: int =  4, freeze_backbone: bool = True) -> nn.Module:
    model = models.resnet18(weights="IMAGENET1K_V1")
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model

def count_parametres(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = build_model(num_classes=4, freeze_backbone=True)
 
    total, trainable = count_parametres(model)
    print(f"Parametres totaux      : {total:,}")
    print(f"Parametres entrainables : {trainable:,} ({100*trainable/total:.1f}%)")
 
    # Test rapide : un faux batch pour verifier que les dimensions passent
    dummy_input = torch.randn(2, 3, 224, 224)  # 2 images factices
    output = model(dummy_input)
    print(f"\nForme de sortie pour un batch de 2 images : {tuple(output.shape)}")
    print("(attendu : (2, 4) -> 2 images, 4 scores de classe chacune)")
 