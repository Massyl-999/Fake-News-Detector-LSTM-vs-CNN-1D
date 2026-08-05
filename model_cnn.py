"""
================================================================================
  model_cnn.py — Modèle CNN 1D pour la détection de fake news
================================================================================
  Architecture :
    Embedding → Conv1D → BatchNorm → Conv1D → GlobalMaxPooling → Dropout
              → Dense (ReLU) → Dropout → Dense (Sigmoid)

  Pourquoi CNN 1D ?
    Les CNN 1D appliquent des filtres glissants sur la séquence de mots pour
    détecter des n-grammes locaux pertinents (expressions caractéristiques des
    fake news). Ils sont plus rapides que les LSTM et capturent bien les
    patterns locaux dans le texte.
================================================================================
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Conv1D, GlobalMaxPooling1D,
    Dense, Dropout, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam


# ─── Hyperparamètres du modèle ────────────────────────────────────────────────
EMBEDDING_DIM   = 64    # Dimension des vecteurs d'embedding
NUM_FILTERS     = 128   # Nombre de filtres dans la couche convolutive
KERNEL_SIZE     = 5     # Taille des fenêtres convolutives (5 mots voisins)
DROPOUT_RATE    = 0.5   # ↑ Augmenté (0.3 → 0.5) : régularisation plus forte
                        #   pour éviter l'overfitting sur le plus grand dataset
LEARNING_RATE   = 1e-3  # Taux d'apprentissage initial (sera réduit par ReduceLROnPlateau)


def build_cnn_model(vocab_size: int, max_seq_length: int) -> Sequential:
    """
    Construit et compile le modèle CNN 1D.

    Paramètres :
        vocab_size     : taille du vocabulaire (nombre de mots uniques)
        max_seq_length : longueur des séquences en entrée

    Retourne :
        model : modèle Keras compilé, prêt à l'entraînement
    """

    model = Sequential(name="CNN1D_FakeNews_Detector")

    # ── Couche 0 : Input explicite ────────────────────────────────────────────
    model.add(Input(shape=(max_seq_length,), name="input"))

    # ── Couche 1 : Embedding ──────────────────────────────────────────────────
    # Chaque mot est représenté par un vecteur dense de dimension EMBEDDING_DIM.
    model.add(Embedding(
        input_dim  = vocab_size,
        output_dim = EMBEDDING_DIM,
        name       = "embedding"
    ))

    # ── Couche 2 : Conv1D ─────────────────────────────────────────────────────
    # NUM_FILTERS filtres de taille KERNEL_SIZE détectent des patterns locaux
    # (ex. expressions typiques des fake news comme "choc total" ou "secret caché").
    model.add(Conv1D(
        filters     = NUM_FILTERS,
        kernel_size = KERNEL_SIZE,
        activation  = "relu",
        padding     = "same",       # conserve la longueur de séquence
        name        = "conv1d"
    ))

    # ── Couche 3 : BatchNormalization ─────────────────────────────────────────
    # Normalise les activations → stabilise et accélère l'entraînement.
    model.add(BatchNormalization(name="batch_norm"))

    # ── Couche 4 : Conv1D supplémentaire ──────────────────────────────────────
    # Deuxième couche convolutive pour capter des patterns plus abstraits.
    model.add(Conv1D(
        filters     = 64,
        kernel_size = 3,
        activation  = "relu",
        padding     = "same",
        name        = "conv1d_2"
    ))

    # ── Couche 5 : GlobalMaxPooling1D ─────────────────────────────────────────
    # Pour chaque filtre, conserve uniquement la valeur maximale sur toute la
    # séquence → rend le modèle invariant à la position du pattern dans le texte.
    model.add(GlobalMaxPooling1D(name="global_max_pool"))

    # ── Couche 6 : Dropout ────────────────────────────────────────────────────
    model.add(Dropout(DROPOUT_RATE, name="dropout"))

    # ── Couche 7 : Dense cachée ───────────────────────────────────────────────
    model.add(Dense(64, activation="relu", name="dense_hidden"))

    # ── Couche 8 : Dropout final ──────────────────────────────────────────────
    model.add(Dropout(0.3, name="dropout_2"))   # ↑ Augmenté (0.2 → 0.3)

    # ── Couche 9 : Dense de sortie ────────────────────────────────────────────
    # Sigmoid → probabilité entre 0 et 1. > 0.5 = Real, ≤ 0.5 = Fake.
    model.add(Dense(1, activation="sigmoid", name="output"))

    # ── Compilation ───────────────────────────────────────────────────────────
    model.compile(
        optimizer = Adam(learning_rate=LEARNING_RATE),
        loss      = "binary_crossentropy",
        metrics   = ["accuracy"]
    )

    model.summary()
    return model
