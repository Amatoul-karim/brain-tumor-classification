Système d'analyse d'images médicales pour la détection d'anomalies

Classification automatique de tumeurs cérébrales (gliome, méningiome, tumeur pituitaire, absence de tumeur) à partir d'IRM, par transfer learning (ResNet18) avec interprétabilité Grad-CAM.

Projet de mémoire de Licence — Data Science, Intelligence Artificielle et Big Data.

Résultats
6 878 images uniques après nettoyage (sur 7 200), split stratifié 70/15/15.
Accuracy validation : 89,06 % — Accuracy test : 88,00 %.
F1-score par classe : 0,80 à 0,94.
Pipeline
Étape	Script	Rôle
1	nettoyage.py	Déduplication et split stratifié des données
2	dataset.py	Dataset / DataLoader PyTorch avec augmentation
3	model.py	ResNet18 pré-entraîné, backbone gelé
4	train.py	Entraînement avec early stopping
5	evaluation.py	Évaluation sur le jeu de test (matrice de confusion, F1)
6	gradcam.py	Cartes d'interprétabilité Grad-CAM
7	predict.py / app.py	Inférence et interface Streamlit
Installation
bash
python -m venv env
env\Scripts\activate        # Windows
pip install -r requirements.txt
Utilisation
bash
python nettoyage.py         # 1. Préparer les données (attend data/Training, data/Testing)
python dataset.py           # 2. Vérifier le chargement des données
python model.py             # 3. Vérifier le modèle
python train.py             # 4. Entraîner (génère best_model.pt)
python evaluation.py        # 5. Évaluer sur le test
python gradcam.py           # 6. Générer les cartes Grad-CAM
streamlit run app.py        # 7. Lancer l'interface de démonstration
Jeu de données

Brain Tumor MRI Dataset (Kaggle).

Avertissement

Outil de recherche académique.