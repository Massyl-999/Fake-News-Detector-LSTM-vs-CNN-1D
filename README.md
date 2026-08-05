# 🔍 Fake News Detector — LSTM vs CNN 1D

Détection automatique de fake news dans des articles de presse en anglais, à l'aide de deux architectures de Deep Learning entraînées et comparées sur le dataset **ISOT Fake News**, avec une interface **Streamlit** pour tester le modèle en direct.

## 📌 Aperçu du projet

Ce projet compare deux architectures de réseaux de neurones pour la classification binaire de textes (**Real** vs **Fake**) :

| Modèle | Approche | Point fort |
|---|---|---|
| **LSTM** | Réseau récurrent | Capture le contexte global et les dépendances à long terme dans le texte |
| **CNN 1D** | Convolution sur séquences | Détecte des patterns locaux (n-grammes) caractéristiques des fake news, entraînement plus rapide |

Pipeline complet : nettoyage de texte → tokenisation → entraînement → évaluation → comparaison → démo interactive.

## 🗂️ Structure du repository

```
.
├── app.py                    # Interface Streamlit (démo interactive)
├── data_preprocessing.py     # Chargement, nettoyage, tokenisation des données
├── model_lstm.py              # Architecture du modèle LSTM
├── model_cnn.py                # Architecture du modèle CNN 1D
├── train_and_evaluate.py     # Entraînement, évaluation, graphiques, comparaison
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 📊 Dataset

Le projet utilise le **[ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)** (également disponible sur [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)), composé de deux fichiers :
- `True.csv` — articles réels
- `Fake.csv` — articles de fake news

⚠️ Les fichiers CSV ne sont **pas inclus** dans ce repository (taille + droits de redistribution). Télécharge-les et place-les à la racine du projet avant l'entraînement.

## ⚙️ Installation

```bash
git clone https://github.com/<ton-username>/fake-news-detector.git
cd fake-news-detector
python -m venv venv
source venv/bin/activate      # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Utilisation

### 1. Entraîner les modèles

Place `True.csv` et `Fake.csv` à la racine du projet, puis :

```bash
python train_and_evaluate.py
```

Cela va :
- prétraiter les données et sauvegarder `tokenizer.pkl`
- entraîner le LSTM puis le CNN 1D (avec early stopping et réduction du learning rate)
- sauvegarder les meilleurs poids (`best_model_lstm.h5`, `best_model_cnn.h5`)
- générer les courbes d'entraînement et matrices de confusion (`.png`)
- sauvegarder les métriques (`results_lstm.json`, `results_cnn.json`, `comparison_results.json`)

### 2. Lancer la démo interactive

```bash
streamlit run app.py
```

L'interface permet de choisir le modèle (LSTM ou CNN), de tester des exemples prédéfinis ou de saisir un texte libre, et affiche la prédiction (Fake/Real) avec un score de confiance.

**Sur Google Colab :**
```python
!pip install streamlit pyngrok
!streamlit run app.py &
from pyngrok import ngrok
public_url = ngrok.connect(8501)
print(public_url)
```

## 🧠 Détails techniques

- **Prétraitement** : minuscules, suppression des URLs/chiffres/ponctuation, tokenisation Keras (vocabulaire max 20 000 mots), padding/troncature à 300 tokens.
- **Split** : 70 % train / 15 % validation / 15 % test, stratifié.
- **LSTM** : Embedding → SpatialDropout1D → LSTM(64) → Dropout → Dense(32, ReLU) → Dense(1, sigmoid).
- **CNN 1D** : Embedding → Conv1D(128) → BatchNorm → Conv1D(64) → GlobalMaxPooling1D → Dropout → Dense(64, ReLU) → Dropout → Dense(1, sigmoid).
- **Callbacks** : `EarlyStopping` (patience=4), `ModelCheckpoint` (meilleur val_accuracy), `ReduceLROnPlateau` (patience=2, facteur 0.2).

## 📈 Résultats

*(à compléter après exécution — voir section suivante)*

| Modèle | Test Accuracy | Test Loss | Temps d'entraînement |
|---|---|---|---|
| LSTM | — | — | — |
| CNN 1D | — | — | — |

## 🐛 Corrections apportées

Lors de la préparation de ce repo, un bug de compatibilité a été corrigé dans `train_and_evaluate.py` : selon la version de TensorFlow/Keras installée, `ReduceLROnPlateau` enregistre le learning rate dans `history.history` sous la clé `"lr"` (TF < 2.11) ou `"learning_rate"` (TF ≥ 2.11 / Keras 3). Le code gère maintenant les deux cas, pour éviter que la courbe de learning rate et la métrique `final_lr` ne soient silencieusement absentes des résultats.

## 📚 Technologies

`Python` · `TensorFlow / Keras` · `scikit-learn` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `Streamlit`

## 📄 Licence

Ce projet est sous licence MIT — voir le fichier [LICENSE](LICENSE).

## ⚠️ Avertissement

Ce projet est réalisé à des fins académiques et pédagogiques. Les prédictions du modèle sont indicatives et ne remplacent pas une vérification humaine des faits auprès de sources fiables.
