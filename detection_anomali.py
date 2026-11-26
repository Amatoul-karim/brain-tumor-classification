
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from dataset import build_dataloaders
from model import build_model

CHECKPOINT_PATH = Path("best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ANOMALY_THRESHOLD = 0.5


def main():
    print(f"Device utilise : {DEVICE}\n")

    _, _, test_loader, class_names = build_dataloaders()
    notumor_idx = class_names.index("notumor")
    tumor_indices = [i for i in range(len(class_names)) if i != notumor_idx]
    tumor_class_names = [class_names[i] for i in tumor_indices]

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model = build_model(num_classes=len(class_names), freeze_backbone=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    print("Classes du modele (inchangees) :", class_names)
    print(f"'{class_names[notumor_idx]}' = cas normal ; les {len(tumor_indices)} autres = anomalies\n")

    all_probs = []
    all_true_idx = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_true_idx.extend(labels.tolist())

    all_probs = np.concatenate(all_probs, axis=0)
    all_true_idx = np.array(all_true_idx)

    # --- Etage 1 : detection d'anomalie (binaire) ---
    # score d'anomalie = 1 - P(notumor)
    anomaly_scores = 1.0 - all_probs[:, notumor_idx]
    y_pred_anomaly = (anomaly_scores > ANOMALY_THRESHOLD).astype(int)
    y_true_anomaly = (all_true_idx != notumor_idx).astype(int)

    print("=== ETAGE 1 : Detection d'anomalie (binaire) ===\n")
    report_anomaly = classification_report(
        y_true_anomaly, y_pred_anomaly,
        target_names=["Normal (absence de tumeur)", "Anomalie (tumeur presente)"],
        digits=4,
    )
    print(report_anomaly)

    cm_anomaly = confusion_matrix(y_true_anomaly, y_pred_anomaly)
    print("Matrice de confusion binaire (lignes = vrai, colonnes = predit) :")
    print(cm_anomaly)
    print("[[Vrais Normaux, Faux Positifs], [Faux Negatifs, Vrais Positifs]]\n")

    with open("anomaly_report.txt", "w", encoding="utf-8") as f:
        f.write("Detection d'anomalie (binaire) - seuil = {:.2f}\n\n".format(ANOMALY_THRESHOLD))
        f.write(report_anomaly)
        f.write("\nMatrice de confusion :\n")
        f.write(str(cm_anomaly))
    print("Rapport sauvegarde dans anomaly_report.txt\n")

    # --- Etage 2 : classification du sous-type, UNIQUEMENT sur les vraies anomalies 
    # Sous-probleme : parmi les images qui contiennent reellement une tumeur,
    # quelle est la precision de la classification en 3 sous-types ?
    is_true_anomaly = (all_true_idx != notumor_idx)
    sub_true = all_true_idx[is_true_anomaly]
    sub_probs = all_probs[is_true_anomaly][:, tumor_indices]  # ne garder que les 3 colonnes tumeur
    sub_pred_local = sub_probs.argmax(axis=1)  # index local (0,1,2) parmi tumor_indices
    # remapper vers l'index global puis vers un index local coherent pour le rapport
    true_local = np.array([tumor_indices.index(t) for t in sub_true])

    print("=== ETAGE 2 : Classification du sous-type (parmi les anomalies reelles) ===\n")
    report_subtype = classification_report(
        true_local, sub_pred_local, target_names=tumor_class_names, digits=4
    )
    print(report_subtype)

    with open("subtype_report.txt", "w", encoding="utf-8") as f:
        f.write("Classification du sous-type - uniquement parmi les anomalies reelles\n\n")
        f.write(report_subtype)
    print("Rapport sauvegarde dans subtype_report.txt")


if __name__ == "__main__":
    main()