"""
================================================================================
  data_preprocessing.py — Prétraitement des données ISOT Fake News Dataset
================================================================================
  Ce module s'occupe de :
    1. Charger les fichiers True.csv et Fake.csv
    2. Nettoyer le texte (ponctuation, casse, chiffres...)
    3. Tokeniser et encoder les séquences
    4. Diviser en jeux train / validation / test
    5. Sauvegarder le tokenizer pour une utilisation dans Streamlit
================================================================================
"""

import re
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ─── Hyperparamètres de prétraitement ────────────────────────────────────────
MAX_VOCAB_SIZE  = 20_000   # Nombre maximum de mots dans le vocabulaire
MAX_SEQ_LENGTH  = 300      # Longueur maximale d'une séquence (en tokens)
SAMPLE_SIZE     = 20_000   # ↑ Augmenté (10 000 vrais + 10 000 faux)
                           #   Plus de données → meilleure généralisation
TOKENIZER_PATH  = "tokenizer.pkl"


def clean_text(text: str) -> str:
    """
    Nettoie un texte brut en appliquant plusieurs transformations :
      - Conversion en minuscules
      - Suppression des URLs
      - Suppression des chiffres
      - Suppression de la ponctuation
      - Suppression des espaces multiples
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_prepare_data(true_path: str, fake_path: str):
    """
    Charge les deux fichiers CSV, crée les labels, nettoie le texte,
    puis divise les données en ensembles train / validation / test.

    Labels :
        1 → Article vrai (True)
        0 → Article faux (Fake)

    Retourne :
        X_train, X_val, X_test : séquences paddées (numpy arrays)
        y_train, y_val, y_test : labels (numpy arrays)
        tokenizer              : l'objet Tokenizer ajusté sur le train
    """

    # ── 1. Chargement des fichiers CSV ────────────────────────────────────────
    print("[1/5] Chargement des données...")
    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)

    df_true["label"] = 1
    df_fake["label"] = 0

    # ── 2. Échantillonnage équilibré ──────────────────────────────────────────
    # On cap au nombre d'exemples disponibles si SAMPLE_SIZE dépasse le dataset
    half = min(SAMPLE_SIZE // 2, len(df_true), len(df_fake))

    df_true = df_true.sample(n=half, random_state=42)
    df_fake = df_fake.sample(n=half, random_state=42)

    df = pd.concat([df_true, df_fake], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"    → {len(df)} articles chargés ({half} vrais + {half} faux)")

    # ── 3. Nettoyage du texte ─────────────────────────────────────────────────
    print("[2/5] Nettoyage du texte...")
    if "title" in df.columns and "text" in df.columns:
        df["content"] = df["title"] + " " + df["text"]
    elif "text" in df.columns:
        df["content"] = df["text"]
    else:
        df["content"] = df.iloc[:, 0]

    df["content"] = df["content"].apply(clean_text)

    texts  = df["content"].tolist()
    labels = df["label"].values

    # ── 4. Division train / validation / test ─────────────────────────────────
    print("[3/5] Division train / validation / test...")
    # 70% train, 15% validation, 15% test
    X_train_raw, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, random_state=42, stratify=labels
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(f"    → Train: {len(X_train_raw)} | Val: {len(X_val_raw)} | Test: {len(X_test_raw)}")

    # ── 5. Tokenisation ───────────────────────────────────────────────────────
    print("[4/5] Tokenisation et padding...")
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_raw)   # ajustement UNIQUEMENT sur le train

    X_train_seq = tokenizer.texts_to_sequences(X_train_raw)
    X_val_seq   = tokenizer.texts_to_sequences(X_val_raw)
    X_test_seq  = tokenizer.texts_to_sequences(X_test_raw)

    X_train = pad_sequences(X_train_seq, maxlen=MAX_SEQ_LENGTH, padding="post", truncating="post")
    X_val   = pad_sequences(X_val_seq,   maxlen=MAX_SEQ_LENGTH, padding="post", truncating="post")
    X_test  = pad_sequences(X_test_seq,  maxlen=MAX_SEQ_LENGTH, padding="post", truncating="post")

    # ── 6. Sauvegarde du tokenizer ────────────────────────────────────────────
    print("[5/5] Sauvegarde du tokenizer...")
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"    → Tokenizer sauvegardé dans '{TOKENIZER_PATH}'")

    return X_train, X_val, X_test, y_train, y_val, y_test, tokenizer


def preprocess_single_text(text: str, tokenizer: Tokenizer) -> np.ndarray:
    """
    Prétraite un seul texte saisi par l'utilisateur (pour Streamlit).
    Applique le même nettoyage, tokenisation et padding que pour l'entraînement.

    Retourne un numpy array de forme (1, MAX_SEQ_LENGTH).
    """
    cleaned  = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded   = pad_sequences(sequence, maxlen=MAX_SEQ_LENGTH, padding="post", truncating="post")
    return padded
