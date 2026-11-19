import torch

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

NETOY_DIR = Path("data_clean")
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf

def build_dataloaders():
    train_tf, eval_tf = build_transforms()
    train_ds = datasets.ImageFolder(NETOY_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(NETOY_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(NETOY_DIR / "test", transform=eval_tf)

    assert train_ds.classes == val_ds.classes == test_ds.classes, \
        "Mapping de classes incoherent entre train/val/test !"
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    ) 
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )
    class_names = train_ds.classes
    return train_loader, val_loader, test_loader, class_names

if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_names = build_dataloaders()
 
    print(f"Classes (ordre = index utilise par le modele) : {class_names}")
    print(f"Train : {len(train_loader.dataset)} images, {len(train_loader)} batches")
    print(f"Val   : {len(val_loader.dataset)} images, {len(val_loader)} batches")
    print(f"Test  : {len(test_loader.dataset)} images, {len(test_loader)} batches")
 
    # Verification rapide : on tire un batch et on affiche sa forme
    images, labels = next(iter(train_loader))
    print(f"\nUn batch d'entrainement : images {tuple(images.shape)}, labels {tuple(labels.shape)}")
    print(f"Valeurs labels dans ce batch : {labels.tolist()[:10]} ...")