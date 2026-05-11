"""Helpers pour l'évaluation et la visualisation des résultats."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    accuracy_score, f1_score, precision_score, recall_score,
    ConfusionMatrixDisplay,
)
import pandas as pd


def summary_table(results: list[dict]) -> pd.DataFrame:
    """
    results : liste de dicts {name, y_true, y_pred, y_prob}
    Retourne un DataFrame de métriques comparatives.
    """
    rows = []
    for r in results:
        rows.append({
            "Modèle":             r["name"],
            "Accuracy":           f"{accuracy_score(r['y_true'], r['y_pred'])*100:.2f}%",
            "Précision (spam)":   f"{precision_score(r['y_true'], r['y_pred'])*100:.2f}%",
            "Rappel (spam)":      f"{recall_score(r['y_true'], r['y_pred'])*100:.2f}%",
            "F1 (spam)":          f"{f1_score(r['y_true'], r['y_pred'])*100:.2f}%",
            "ROC-AUC":            f"{roc_auc_score(r['y_true'], r['y_prob']):.4f}",
        })
    return pd.DataFrame(rows).set_index("Modèle")


def plot_results(results: list[dict], save_path=None):
    """Affiche les matrices de confusion et les courbes ROC côte à côte."""
    n = len(results)
    fig, axes = plt.subplots(1, n + 1, figsize=(6 * (n + 1), 4))

    colors = ["steelblue", "tomato", "seagreen"]
    for i, r in enumerate(results):
        cm = confusion_matrix(r["y_true"], r["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(
            ax=axes[i], colorbar=False
        )
        axes[i].set_title(r["name"], fontsize=11)

    ax_roc = axes[-1]
    for r, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        auc = roc_auc_score(r["y_true"], r["y_prob"])
        ax_roc.plot(fpr, tpr, label=f"{r['name']} (AUC={auc:.4f})", color=color, lw=2)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("Courbes ROC — Test Set")
    ax_roc.legend(fontsize=9)
    ax_roc.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
