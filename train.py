import time
import torch
import torch.nn as nn 
import torch.optim as optim

from pathlib import Path
from dataset import build_dataloaders
from model import build_model

NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
PATIENCE = 4
CHECKPOINT_PATH = Path("best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_one_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train()if train else model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main ():
    print(f"Device utilise : {DEVICE}\n")
    train_loader, val_loader, test_loader, class_names = build_dataloaders()
    print(f"Classes : {class_names}\n")
    model = build_model(num_classes=len(class_names), freeze_backbone=True)
    model = model.to(DEVICE)
 
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )

    best_val_acc = 0.0
    epochs_without_improvement = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = run_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, train=True
        )
        val_loss, val_acc = run_one_epoch(
            model, val_loader, criterion, optimizer, DEVICE, train=False
        )

        elapsed = time.time( ) - t0
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoque {epoch:2d}/{NUM_EPOCHS} ({elapsed:.0f}s) |"
            f"train loss = {train_loss:.4f} acc={train_acc:.4f} |"
            f"val loss={val_loss:.4f} acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "class_names": class_names},
                CHECKPOINT_PATH,
            )
            print(f" -> Nouveau meilleur modele sauvgarde (val_acc={val_acc:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"\nArret anticipe : pas d'amelioration depuis {PATIENCE} epoques.")
                break

    
    print(f"\nEntrainement termine. Meilleure accuracy validation : {best_val_acc:.4f}")
    print(f"Modele sauvegarde dans : {CHECKPOINT_PATH.resolve()}")
    print("\nHistorique complet (pour vos courbes dans le memoire) :")
    for k, v in history.items():
        print(f"  {k}: {[round(x, 4) for x in v]}")

if __name__ == "__main__":
    main()