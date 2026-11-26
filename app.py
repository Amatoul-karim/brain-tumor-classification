
import streamlit as st
import torch
from PIL import Image

from prediction import load_model, predict
from gradcam import GradCAM, denormalize, overlay_heatmap

ANOMALY_THRESHOLD = 0.5

st.set_page_config(page_title="Detection d'anomalies - IRM cerebrale", layout="centered")

st.title("Système de détection d'anomalies sur IRM cérébrale")
st.caption(
    "Projet de fin d'études — Data Science, IA & Big Data. "
    "Outil d'aide à la décision : ne remplace pas un avis médical."
)

st.warning(
    "⚠️ Outil de recherche académique uniquement. Ne doit en aucun cas être "
    "utilisé pour un diagnostic médical réel."
)

uploaded_file = st.file_uploader(
    "Déposez une image IRM (coupe axiale/coronale/sagittale, format JPG/PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Image chargée", use_container_width=True)

    with st.spinner("Analyse en cours..."):
        # --- Probabilites sur les 4 classes (modele inchange) ---
        pred_class, confidences = predict(image)

        # --- Etage 1 : detection d'anomalie, derivee de P(notumor) ---
        p_normal = confidences["notumor"]
        anomaly_score = 1.0 - p_normal
        is_anomaly = anomaly_score > ANOMALY_THRESHOLD

        # --- Etage 2 : sous-type, seulement si une anomalie est detectee ---
        tumor_classes = {k: v for k, v in confidences.items() if k != "notumor"}
        subtype_pred = max(tumor_classes, key=tumor_classes.get)
        # confiance du sous-type, renormalisee parmi les 3 classes tumeur
        tumor_total = sum(tumor_classes.values())
        subtype_confidence = tumor_classes[subtype_pred] / tumor_total if tumor_total > 0 else 0.0

        # --- Grad-CAM sur la classe predite par le modele a 4 sorties ---
        model, class_names, eval_tf = load_model()
        input_tensor = eval_tf(image).unsqueeze(0)
        input_tensor.requires_grad_(True)

        gradcam = GradCAM(model)
        pred_idx = class_names.index(pred_class)
        cam = gradcam.generate(input_tensor, class_idx=pred_idx)

        image_np = denormalize(input_tensor.squeeze(0))
        overlay = overlay_heatmap(image_np, cam)

    with col2:
        st.image(overlay, caption="Zone d'attention du modèle (Grad-CAM)", use_container_width=True)

    st.divider()

    # --- Etage 1 : affichage----
    st.subheader("Étage 1 — Détection d'anomalie")
    if is_anomaly:
        st.error(f"⚠️ Anomalie détectée — score : {anomaly_score*100:.1f}%")
    else:
        st.success(f"✓ Aucune anomalie détectée — confiance : {p_normal*100:.1f}%")

    st.progress(float(anomaly_score), text=f"Score d'anomalie : {anomaly_score*100:.1f}%")

    # --- Etage 2 : affichage, seulement si anomalie ---
    if is_anomaly:
        st.subheader("Étage 2 — Type de tumeur")
        st.write(f"Type le plus probable : **{subtype_pred}** ({subtype_confidence*100:.1f}%)")
        sorted_tumor = dict(sorted(tumor_classes.items(), key=lambda x: -x[1]))
        st.bar_chart(sorted_tumor)

        if subtype_confidence < 0.60:
            st.info(
                f"Confiance relativement faible ({subtype_confidence*100:.1f}%) entre les "
                "sous-types : ce cas mérite une attention particulière (confusion fréquente "
                "entre gliome et méningiome, voir chapitre 5 du mémoire)."
            )
    else:
        st.caption("Pas de classification de sous-type : aucune anomalie détectée à l'étage 1.")

    with st.expander("Détail des 4 probabilités brutes du modèle"):
        sorted_confidences = dict(sorted(confidences.items(), key=lambda x: -x[1]))
        st.bar_chart(sorted_confidences)
else:
    st.info("Chargez une image pour lancer l'analyse.")
