"""
================================================================================
  model_lstm.py — Modèle LSTM pour la détection de fake news
================================================================================
  Architecture :
    Embedding → SpatialDropout → LSTM → Dropout → Dense (ReLU) → Dense (Sigmoid)

  Pourquoi LSTM ?
    Les LSTM (Long Short-Term Memory) sont des réseaux récurrents capables de
    capturer les dépendances à long terme dans une séquence de mots. Ils sont
    particulièrement efficaces pour comprendre le contexte global d'un article.
================================================================================
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, SpatialDropout1D, Input
)
from tensorflow.keras.optimizers import Adam


# ─── Hyperparamètres du modèle ────────────────────────────────────────────────
EMBEDDING_DIM   = 64    # Dimension des vecteurs d'embedding
LSTM_UNITS      = 64    # Nombre de cellules LSTM
DROPOUT_RATE    = 0.5   # ↑ Augmenté (0.3 → 0.5) : régularisation plus forte
                        #   pour éviter l'overfitting sur le plus grand dataset
LEARNING_RATE   = 1e-3  # Taux d'apprentissage initial (sera réduit par ReduceLROnPlateau)


def build_lstm_model(vocab_size: int, max_seq_length: int) -> Sequential:
    """
    Construit et compile le modèle LSTM.

    Paramètres :
        vocab_size     : taille du vocabulaire (nombre de mots uniques)
        max_seq_length : longueur des séquences en entrée

    Retourne :
        model : modèle Keras compilé, prêt à l'entraînement
    """

    model = Sequential(name="LSTM_FakeNews_Detector")

    # ── Couche 0 : Input explicite ────────────────────────────────────────────
    model.add(Input(shape=(max_seq_length,), name="input"))

    # ── Couche 1 : Embedding ──────────────────────────────────────────────────
    # Transforme chaque entier (index de mot) en un vecteur dense de dimension EMBEDDING_DIM.
    model.add(Embedding(
        input_dim  = vocab_size,
        output_dim = EMBEDDING_DIM,
        name       = "embedding"
    ))

    # ── Couche 2 : SpatialDropout1D ───────────────────────────────────────────
    # Désactive des dimensions entières d'embedding (canaux) plutôt que des
    # neurones individuels. Adapté aux séquences, réduit la co-adaptation.
    model.add(SpatialDropout1D(DROPOUT_RATE, name="spatial_dropout"))

    # ── Couche 3 : LSTM ───────────────────────────────────────────────────────
    # Lit la séquence mot par mot et maintient un état caché qui capture
    # le contexte accumulé. return_sequences=False → état final uniquement.
    model.add(LSTM(
        units             = LSTM_UNITS,
        dropout           = DROPOUT_RATE,   # dropout sur les entrées
        recurrent_dropout = 0.3,            # ↑ Augmenté (0.2 → 0.3)
        name              = "lstm"
    ))

    # ── Couche 4 : Dropout ────────────────────────────────────────────────────
    model.add(Dropout(DROPOUT_RATE, name="dropout"))

    # ── Couche 5 : Dense cachée ───────────────────────────────────────────────
    model.add(Dense(32, activation="relu", name="dense_hidden"))

    # ── Couche 6 : Dense de sortie ────────────────────────────────────────────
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
