import torch
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from dataset import build_dataloaders
from model import build_model

CHECKPOINT_PATH = Path("best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_predictions(model, loader,device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    return all_labels, all_preds

def main():
    print(f"Device utiliser : {DEVICE}\n")
    _, _, test_loader, class_names = build_dataloaders()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    saved_class_names = checkpoint["class_names"]
    assert saved_class_names == class_names, (
        "Les classes du checkpoint ne correspondent pas a celles du dataset actuel ! "
        "Avez-vous regenere data_clean/ depuis l'entrainement ?"
    )
    model = build_model(num_classes=len(class_names), freeze_backbone=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)

    print(f"Modele charge depuis {CHECKPOINT_PATH}\n")
    print("Evaluation sur le split TEST (jamais vu pendant entrainement/validation)...\n")
 
    y_true, y_pred = get_predictions(model, test_loader, DEVICE)
    raport = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(raport)

    with open("test_raport_test", "w", encoding="utf-8") as f:
        f.write(raport)
    print("Rapport sauvegarde dans test_raport.txt")

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    print("\nMatrice de confusion (lignes = vraie classe, colonnes = predite) :")
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    plt.title("Matrice de confusion - Test set")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("\nMatrice de confusion sauvegardee dans confusion_matrix.png")
 
 
if __name__ == "__main__":
    main()