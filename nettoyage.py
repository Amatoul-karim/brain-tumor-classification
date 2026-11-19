import hashlib
import os
import random
import shutil


from pathlib import Path 
from PIL import Image 
from sklearn.model_selection import train_test_split
from tqdm import tqdm


DOS_DIR = Path("data")
NETOY_DIR = Path("data_clean")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = (224, 224)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

random.seed(SEED)

def file_hash(path: Path) -> str:
    """Hash perceptuel/exact base sur les pixels (insensible au nom de fichier
    et au format de compression), pour detecter les vrais doublons."""
        
    with Image.open(path) as im:
        im = im.convert("L")
        return hashlib.md5(im.tobytes() + str(im.size).encode()).hexdigest()

def collect_unique_files():
    unique_by_class = {c: [] for c in CLASSES}
    seen_hashes = {c: set() for c in CLASSES}
    n_total, n_dupes = 0, 0

    for split in ["Training", "Testing"]:
        for cls in CLASSES:
            folder = DOS_DIR / split / cls
            if not folder.exists():
                continue
            for f in sorted(folder.iterdir()):
                if not f.is_file():
                    continue
                n_total += 1
                h = file_hash(f)
                if h in seen_hashes[cls]:
                    n_dupes += 1
                    continue
                seen_hashes[cls].add(h)
                unique_by_class[cls].append(f)

    print(f"Fichier examines : {n_dupes}")
    print(f"Doublon supprimer : {n_dupes}")
    for c in CLASSES:
        print(f" {c:12s} -> {len(unique_by_class[c])} images uniques")
    return unique_by_class

def make_splits(unique_by_class):
    splits = {"train": {}, "val": {}, "test":{}}
    for cls, files in unique_by_class.items():
        train_files, temp_files = train_test_split(
            files, train_size=SPLIT_RATIOS["train"], random_state=SEED, shuffle=True
        )
        val_ratio_of_temp = SPLIT_RATIOS["val"] / (SPLIT_RATIOS["val"] + SPLIT_RATIOS["test"])
        val_files, test_files = train_test_split(
            temp_files, train_size=val_ratio_of_temp, random_state=SEED, shuffle=True
        )
        splits["train"][cls] = train_files
        splits["val"][cls] = val_files
        splits["test"][cls] = test_files
    return splits

def export_splits(splits):
    if NETOY_DIR.exists():
        shutil.rmtree(NETOY_DIR)

    for split_name, per_class in splits.items():
        for cls, files in per_class.items():
            out_dir = NETOY_DIR / split_name / cls
            out_dir.mkdir(parents=True, exist_ok = True)
            for i, f in enumerate(tqdm(files, desc=f"{split_name}/{cls}")):
                with Image.open(f) as im:
                    im = im.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
                    im.save(out_dir / f"{cls}_{i:05d}.jpg", quality=95)

def main():
    print("=== Etape 1 : nettoyage et split stratifie ===\n")
    unique_by_class = collect_unique_files()
    print("\nConstruction des splits train/val/test...")
    splits = make_splits(unique_by_class)
 
    print("\nRecapitulatif du split :")
    for split_name, per_class in splits.items():
        total = sum(len(v) for v in per_class.values())
        detail = ", ".join(f"{c}={len(v)}" for c, v in per_class.items())
        print(f"  {split_name:5s} : {total:5d} images  ({detail})")
 
    print(f"\nExport vers {NETOY_DIR}/ (resize {IMG_SIZE[0]}x{IMG_SIZE[1]}, RGB)...")
    export_splits(splits)
    print("\nTermine. Les donnees propres sont dans data_clean/train|val|test/<classe>/")
if __name__ == "__main__":

    main()
