import numpy as np
import streamlit as st
import torch

from PIL import Image
from prediction import load_model, predict
from gradcam import GradCAM, denormalize, overlay_heatmap

st.set_page_config(page_title="Detection d'anomalie cerebrala - IRM", layout="centered")
st.title("Systeme danalyse d'IRM cerebrale")
st.caption(
    "Projet de fin d'etudes - Classification de tumeurs cerebrales par deep learning. "
    "Outil d'aide a la decision : ne remplace pas un avis medical."
)

st.warning(
    "⚠️ Outil de recherche academique uniquement. Ne doit en aucun cas etre "
    "utilise pour un diagnostic medical reel."
)

uploaded_file = st.file_uploader(
    "Deposez une image IRM (coupe axiale/coronale/sagittale, format JPG/PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
 
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Image chargee", use_container_width=True)
 
    with st.spinner("Analyse en cours..."):
        # --- Prediction + confiances ---
        pred_class, confidences = predict(image)
 
        # --- Grad-CAM : on refait un forward/backward dedie, car predict()
        # tourne en mode torch.no_grad() (plus rapide), incompatible avec
        # le calcul de gradient necessaire a Grad-CAM. ---
        model, class_names, eval_tf = load_model()
        input_tensor = eval_tf(image).unsqueeze(0)
        input_tensor.requires_grad_(True)
 
        gradcam = GradCAM(model)
        pred_idx = class_names.index(pred_class)
        cam = gradcam.generate(input_tensor, class_idx=pred_idx)
 
        image_np = denormalize(input_tensor.squeeze(0))
        overlay = overlay_heatmap(image_np, cam)
 
    with col2:
        st.image(overlay, caption="Zone d'attention du modele (Grad-CAM)", use_container_width=True)
 
    st.subheader(f"Prediction : **{pred_class}**")
 
    st.write("Confiance par classe :")
    # Tri decroissant pour que la classe predite apparaisse en premier
    sorted_confidences = dict(sorted(confidences.items(), key=lambda x: -x[1]))
    st.bar_chart(sorted_confidences)
 
    top_conf = confidences[pred_class]
    if top_conf < 0.60:
        st.info(
            f"Confiance relativement faible ({top_conf*100:.1f}%) : les classes sont "
            "proches, ce cas merite une attention particuliere."
        )
else:
    st.info("Chargez une image pour lancer l'analyse.")