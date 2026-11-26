import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from pathlib import Path
from PIL import Image
from dataset import build_transforms, IMAGENET_MEAN, IMAGENET_STD
from model import build_model

CHECKPOINT_PATH = Path("best_model.pt")
TEST_DIR = Path("data_clean/test")
OUTPUT_DIR = Path("gradcam_outputs")
N_PER_CLASS = 3
N_MISCLASSIFIED = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

random.seed(SEED)

class GradCAM:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None

        target_layer = model.layer4
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Inverse la normalisation ImageNet pour reafficher l'image originale."""
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    img = tensor.detach().cpu().numpy() * std + mean
    img = np.clip(img, 0, 1)
    return np.transpose(img, (1, 2, 0)) 

def overlay_heatmap(image: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Superpose la carte de chaleur (redimensionnee) sur l'image originale."""
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (image.shape[1], image.shape[0]), Image.BILINEAR
    )) / 255.0
    heatmap = cm.jet(cam_resized)[:, :, :3]  # colormap jet, on jette l'alpha
    overlay = 0.5 * image + 0.5 * heatmap
    return np.clip(overlay, 0, 1)

def save_figure(image, cam, overlay, true_label, pred_label, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title("Image originale")
    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Carte Grad-CAM")
    axes[2].imshow(overlay)
    axes[2].set_title("Superposition")
    for ax in axes:
        ax.axis("off")
 
    status = "CORRECT" if true_label == pred_label else "ERREUR"
    fig.suptitle(f"Vrai: {true_label} | Predit: {pred_label} | {status}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)

def main():
    print(f"Device utilise : {DEVICE}\n")
 
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]
 
    model = build_model(num_classes=len(class_names), freeze_backbone=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
 
    gradcam = GradCAM(model)
    _, eval_tf = build_transforms()
 
    OUTPUT_DIR.mkdir(exist_ok=True)
    correct_dir = OUTPUT_DIR / "corrects"
    error_dir = OUTPUT_DIR / "erreurs"
    correct_dir.mkdir(exist_ok=True)
    error_dir.mkdir(exist_ok=True)

     # recensement de tous les fichiers de test avec leur vraie classe
    all_files = []
    for cls in class_names:
        for f in (TEST_DIR / cls).iterdir():
            if f.is_file():
                all_files.append((f, cls))
    random.shuffle(all_files)
 
    n_correct_saved = {c: 0 for c in class_names}
    n_errors_saved = 0
 
    for file_path, true_label in all_files:
        if n_errors_saved >= N_MISCLASSIFIED and all(
            n >= N_PER_CLASS for n in n_correct_saved.values()
        ):
            break
 
        image_pil = Image.open(file_path).convert("RGB")
        input_tensor = eval_tf(image_pil).unsqueeze(0).to(DEVICE)
 
        # Premiere passe (sans grad) pour obtenir la prediction
        with torch.no_grad():
            output = model(input_tensor)
            pred_idx = output.argmax(dim=1).item()
        pred_label = class_names[pred_idx]
 
        is_correct = pred_label == true_label
        if is_correct and n_correct_saved[true_label] >= N_PER_CLASS:
            continue
        if not is_correct and n_errors_saved >= N_MISCLASSIFIED:
            continue
 
        # Deuxieme passe : Grad-CAM a besoin des gradients, donc input_tensor
        # doit demander requires_grad (fait implicitement via le backward)
        input_tensor.requires_grad_(True)
        cam = gradcam.generate(input_tensor, class_idx=pred_idx)
 
        image_np = denormalize(input_tensor.squeeze(0))
        overlay = overlay_heatmap(image_np, cam)
 
        if is_correct:
            out_path = correct_dir / f"{true_label}_{n_correct_saved[true_label]}.png"
            n_correct_saved[true_label] += 1
        else:
            out_path = error_dir / f"{true_label}_as_{pred_label}_{n_errors_saved}.png"
            n_errors_saved += 1
 
        save_figure(image_np, cam, overlay, true_label, pred_label, out_path)
        print(f"Sauvegarde : {out_path} ({'correct' if is_correct else 'ERREUR'})")
 
    print(f"\nTermine. Images dans {OUTPUT_DIR}/corrects/ et {OUTPUT_DIR}/erreurs/")
    print("Regardez en priorite les erreurs glioma<->meningioma : Grad-CAM vous dira")
    print("si le modele regarde une zone plausible meme quand il se trompe de classe,")
    print("ou s'il s'est appuie sur un indice non pertinent (bord du cerveau, texte, etc).")
 
 
if __name__ == "__main__":
    main()