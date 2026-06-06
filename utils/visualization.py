from typing import Dict, List

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_training_log(history: Dict[str, List[float]], save_path: str) -> None:
    """Save a 3-panel training curves figure (UAR / Accuracy / Loss)."""
    epochs = range(1, len(history['train_uar']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history['train_uar'], label='Train UAR')
    axes[0].plot(epochs, history['val_uar'],   label='Val UAR')
    axes[0].set_title('UAR'); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(epochs, history['train_acc'], '--', label='Train Acc')
    axes[1].plot(epochs, history['val_acc'],   '--', label='Val Acc')
    axes[1].set_title('Accuracy'); axes[1].legend(); axes[1].grid(True)

    axes[2].plot(epochs, history['train_loss'], label='Train Loss')
    axes[2].plot(epochs, history['val_loss'],   label='Val Loss')
    axes[2].set_title('Loss'); axes[2].legend(); axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def save_confusion_matrix(
    targets: List[int],
    preds: List[int],
    class_names: List[str],
    save_path: str,
) -> None:
    """Save a percentage-normalised confusion matrix heatmap."""
    cm         = confusion_matrix(targets, preds)
    cm_percent = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6) * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_percent, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        cbar_kws={'label': 'Recall (%)'},
        ax=ax,
    )
    ax.set_title('Validation Confusion Matrix (%)', fontsize=14)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
