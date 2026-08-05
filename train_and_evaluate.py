"""
================================================================================
  train_and_evaluate.py — Entraînement et évaluation des modèles LSTM & CNN
================================================================================
  Ce script orchestre toute la pipeline :
    1. Prétraitement des données
    2. Construction et entraînement du modèle LSTM
    3. Construction et entraînement du modèle CNN 1D
    4. Évaluation sur le test set (accuracy, confusion matrix)
    5. Génération et sauvegarde des graphiques
    6. Comparaison finale des deux modèles

  UTILISATION SUR GOOGLE COLAB :
    1. Uploader True.csv et Fake.csv dans /content/
    2. Installer les dépendances :
         !pip install tensorflow scikit-learn matplotlib seaborn pandas numpy
    3. Exécuter : !python train_and_evaluate.py
================================================================================
"""

import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ── Imports locaux ────────────────────────────────────────────────────────────
from data_preprocessing import (
    load_and_prepare_data, MAX_VOCAB_SIZE, MAX_SEQ_LENGTH
)
from model_lstm import build_lstm_model
from model_cnn  import build_cnn_model


# ─── Configuration ────────────────────────────────────────────────────────────
TRUE_CSV_PATH = "True.csv"    # Chemin vers le fichier des vrais articles
FAKE_CSV_PATH = "Fake.csv"    # Chemin vers le fichier des faux articles
EPOCHS        = 20            # ↑ Augmenté (15 → 20) : ReduceLR permet de profiter
                              #   de plus d'epochs sans surapprentissage
BATCH_SIZE    = 128           # ↑ Augmenté (64 → 128) : entraînement plus rapide
                              #   avec le dataset plus grand


# ─── Fonctions utilitaires ────────────────────────────────────────────────────

def build_callbacks(model_name: str) -> list:
    """
    Construit la liste des callbacks communs aux deux modèles.

    Callbacks utilisés :
      - EarlyStopping      : arrête si val_loss stagne (patience=4)
      - ModelCheckpoint    : sauvegarde le meilleur modèle
      - ReduceLROnPlateau  : réduit le learning rate si val_loss stagne (patience=2)
                             → permet de continuer à apprendre sans diverger

    Retourne une liste de callbacks Keras.
    """
    checkpoint_path = f"best_model_{model_name.lower()}.h5"

    early_stopping = EarlyStopping(
        monitor              = "val_loss",
        patience             = 4,              # ↑ Augmenté (3 → 4) pour laisser
        restore_best_weights = True,           #   le temps à ReduceLR d'agir
        verbose              = 1
    )

    checkpoint = ModelCheckpoint(
        filepath       = checkpoint_path,
        monitor        = "val_accuracy",
        save_best_only = True,
        verbose        = 1
    )

    # ── ReduceLROnPlateau ─────────────────────────────────────────────────────
    # Si val_loss ne s'améliore pas pendant `patience` epochs, le learning rate
    # est multiplié par `factor`. On fixe un plancher avec `min_lr`.
    #
    #   Exemple : lr=0.001 → après stagnation → lr=0.0002 → ... → lr=0.00001
    #
    # Cela permet au modèle de continuer à converger là où un lr fixe stagne.
    reduce_lr = ReduceLROnPlateau(
        monitor   = "val_loss",
        factor    = 0.2,        # nouveau_lr = lr * factor  (réduction de 80%)
        patience  = 2,          # déclenché après 2 epochs sans amélioration
        min_lr    = 1e-5,       # plancher : on ne descend pas en dessous
        verbose   = 1
    )

    return [early_stopping, checkpoint, reduce_lr]


def plot_training_history(history, model_name: str):
    """
    Génère et sauvegarde les graphiques d'accuracy, de loss et de learning rate
    pour un modèle donné.

    Paramètres :
        history    : objet History retourné par model.fit()
        model_name : nom du modèle ("LSTM" ou "CNN")
    """
    # Selon la version de TensorFlow/Keras, ReduceLROnPlateau logue le learning
    # rate sous la clé "lr" (TF < 2.11) ou "learning_rate" (TF >= 2.11 / Keras 3).
    lr_key = "lr" if "lr" in history.history else (
        "learning_rate" if "learning_rate" in history.history else None
    )
    has_lr = lr_key is not None
    ncols  = 3 if has_lr else 2

    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))
    fig.suptitle(f"Courbes d'entraînement — Modèle {model_name}", fontsize=14, fontweight="bold")

    # ── Accuracy ──────────────────────────────────────────────────────────────
    axes[0].plot(history.history["accuracy"],     label="Train",      color="royalblue")
    axes[0].plot(history.history["val_accuracy"], label="Validation", color="tomato", linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ── Loss ──────────────────────────────────────────────────────────────────
    axes[1].plot(history.history["loss"],     label="Train",      color="royalblue")
    axes[1].plot(history.history["val_loss"], label="Validation", color="tomato", linestyle="--")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # ── Learning Rate (si disponible) ─────────────────────────────────────────
    # ReduceLROnPlateau logue le lr dans history → on peut visualiser ses réductions.
    if has_lr:
        axes[2].plot(history.history[lr_key], color="darkorange", marker="o", markersize=4)
        axes[2].set_title("Learning Rate")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("LR")
        axes[2].set_yscale("log")   # échelle log pour mieux voir les réductions
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    filename = f"training_curves_{model_name.lower()}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"    → Graphique sauvegardé : '{filename}'")


def plot_confusion_matrix(y_true, y_pred, model_name: str):
    """
    Génère et sauvegarde la matrice de confusion.

    Paramètres :
        y_true     : labels réels
        y_pred     : labels prédits
        model_name : nom du modèle
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot       = True,
        fmt         = "d",
        cmap        = "Blues",
        xticklabels = ["Fake (0)", "Real (1)"],
        yticklabels = ["Fake (0)", "Real (1)"],
        ax          = ax
    )
    ax.set_title(f"Matrice de Confusion — {model_name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Vrai label")
    ax.set_xlabel("Label prédit")

    filename = f"confusion_matrix_{model_name.lower()}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"    → Matrice de confusion sauvegardée : '{filename}'")
    return cm


def train_and_evaluate(model, model_name: str, X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Entraîne un modèle, évalue ses performances et sauvegarde les résultats.

    Retourne un dictionnaire contenant les métriques clés.
    """
    print(f"\n{'='*60}")
    print(f"  ENTRAÎNEMENT DU MODÈLE {model_name}")
    print(f"{'='*60}")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = build_callbacks(model_name)

    # ── Entraînement ──────────────────────────────────────────────────────────
    start_time = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data = (X_val, y_val),
        epochs          = EPOCHS,
        batch_size      = BATCH_SIZE,
        callbacks       = callbacks,
        verbose         = 1
    )

    training_time = time.time() - start_time
    print(f"\n    ⏱  Temps d'entraînement : {training_time:.1f} secondes")

    # ── Évaluation sur le test set ────────────────────────────────────────────
    print(f"\n[Évaluation sur le Test Set]")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"    → Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"    → Test Loss     : {test_loss:.4f}")

    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    y_pred       = (y_pred_proba >= 0.5).astype(int)

    print(f"\n[Rapport de Classification — {model_name}]")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    # ── Graphiques ────────────────────────────────────────────────────────────
    plot_training_history(history, model_name)
    plot_confusion_matrix(y_test, y_pred, model_name)

    # ── Résultats récapitulatifs ───────────────────────────────────────────────
    results = {
        "model_name"       : model_name,
        "test_accuracy"    : round(float(test_accuracy) * 100, 2),
        "test_loss"        : round(float(test_loss), 4),
        "training_time_s"  : round(training_time, 1),
        "epochs_trained"   : len(history.history["loss"]),
        "best_val_accuracy": round(max(history.history["val_accuracy"]) * 100, 2),
        "final_lr"         : (
            float(history.history["lr"][-1]) if "lr" in history.history
            else float(history.history["learning_rate"][-1]) if "learning_rate" in history.history
            else None
        ),
    }

    results_file = f"results_{model_name.lower()}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\n    → Résultats sauvegardés dans '{results_file}'")

    return results


def print_comparison(results_lstm: dict, results_cnn: dict):
    """
    Affiche un tableau comparatif des deux modèles et indique le meilleur.
    """
    print(f"\n{'='*60}")
    print("  COMPARAISON FINALE DES DEUX MODÈLES")
    print(f"{'='*60}")

    print(f"\n{'Métrique':<30} {'LSTM':>10} {'CNN 1D':>10}")
    print("-" * 52)
    print(f"{'Test Accuracy (%)':<30} {results_lstm['test_accuracy']:>10} {results_cnn['test_accuracy']:>10}")
    print(f"{'Test Loss':<30} {results_lstm['test_loss']:>10} {results_cnn['test_loss']:>10}")
    print(f"{'Meilleure Val Accuracy (%)':<30} {results_lstm['best_val_accuracy']:>10} {results_cnn['best_val_accuracy']:>10}")
    print(f"{'Temps entraînement (s)':<30} {results_lstm['training_time_s']:>10} {results_cnn['training_time_s']:>10}")
    print(f"{'Epochs réalisées':<30} {results_lstm['epochs_trained']:>10} {results_cnn['epochs_trained']:>10}")

    # Affiche le learning rate final si disponible
    if results_lstm.get("final_lr") and results_cnn.get("final_lr"):
        print(f"{'LR final':<30} {results_lstm['final_lr']:>10.6f} {results_cnn['final_lr']:>10.6f}")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*52}")
    if results_lstm["test_accuracy"] > results_cnn["test_accuracy"]:
        winner = "LSTM"
        reason = ("Le LSTM capture mieux les dépendances à long terme dans "
                  "le texte, ce qui est crucial pour comprendre le contexte "
                  "global d'un article de presse.")
    elif results_cnn["test_accuracy"] > results_lstm["test_accuracy"]:
        winner = "CNN 1D"
        reason = ("Le CNN 1D détecte efficacement les patterns locaux "
                  "(n-grammes) caractéristiques des fake news, tout en "
                  "s'entraînant plus rapidement que le LSTM.")
    else:
        winner = "Égalité"
        reason = "Les deux modèles obtiennent des performances similaires."

    print(f"\n  🏆 MEILLEUR MODÈLE : {winner}")
    print(f"\n  Raison : {reason}")
    print(f"{'='*60}\n")

    comparison = {
        "winner"      : winner,
        "reason"      : reason,
        "lstm_results": results_lstm,
        "cnn_results" : results_cnn
    }
    with open("comparison_results.json", "w") as f:
        json.dump(comparison, f, indent=4, ensure_ascii=False)
    print("  → Comparaison sauvegardée dans 'comparison_results.json'")


# ─── Programme principal ──────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "="*60)
    print("  FAKE NEWS DETECTION — LSTM vs CNN 1D")
    print("="*60)

    # ── Étape 1 : Prétraitement ───────────────────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test, tokenizer = load_and_prepare_data(
        true_path = TRUE_CSV_PATH,
        fake_path = FAKE_CSV_PATH
    )

    vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
    print(f"\n  Taille du vocabulaire utilisé : {vocab_size} mots")

    # ── Étape 2 : Modèle LSTM ─────────────────────────────────────────────────
    lstm_model   = build_lstm_model(vocab_size, MAX_SEQ_LENGTH)
    results_lstm = train_and_evaluate(
        lstm_model, "LSTM",
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    # ── Étape 3 : Modèle CNN 1D ───────────────────────────────────────────────
    cnn_model   = build_cnn_model(vocab_size, MAX_SEQ_LENGTH)
    results_cnn = train_and_evaluate(
        cnn_model, "CNN",
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    # ── Étape 4 : Comparaison ─────────────────────────────────────────────────
    print_comparison(results_lstm, results_cnn)

    print("\n✅ Entraînement terminé ! Vous pouvez maintenant lancer l'interface Streamlit.")
    print("   Commande : streamlit run app.py")
