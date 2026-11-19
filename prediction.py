import sys
import torch

from pathlib import Path
from PIL import Image
from dataset import build_transforms
from model import build_model


CHECKPOINT_PATH = Path("best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None
_class_names = None
_eval_tf = None

def load_model():
    global _model, _class_names, _eval_tf
 
    if _model is not None:
        return _model, _class_names, _eval_tf
 
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    _class_names = checkpoint["class_names"]
 
    _model = build_model(num_classes=len(_class_names), freeze_backbone=True)
    _model.load_state_dict(checkpoint["model_state_dict"])
    _model = _model.to(DEVICE)
    _model.eval()
 
    _, _eval_tf = build_transforms()
 
    return _model, _class_names, _eval_tf

def predict(image: Image.Image):
    model, class_names, eval_tf = load_model()
    image = image.convert("RGB")
    input_tensor = eval_tf(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1).squeeze(0).cpu().numpy()

    confidences = {cls: float(p) for cls, p in zip(class_names, probs)}
    pred_class = max(confidences, key=confidences.get)
    return pred_class,confidences


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage : python prediction.py chemin/vers/image.jpg")
        sys.exit(1)
 
    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"Fichier introuvable : {image_path}")
        sys.exit(1)
 
    image = Image.open(image_path)
    pred_class, confidences = predict(image)
 
    print(f"\nImage : {image_path}")
    print(f"Prediction : {pred_class}\n")
    print("Confiance par classe :")
    for cls, conf in sorted(confidences.items(), key=lambda x: -x[1]):
        bar = "#" * int(conf * 40)
        print(f"  {cls:12s} {conf*100:5.1f}%  {bar}")