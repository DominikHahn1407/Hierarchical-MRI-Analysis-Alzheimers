import numpy as np
import matplotlib.pyplot as plt

def plot_confusion_matrices(cm1, cm2, labels=None,
                                title1="Hierarchical Approach",
                                title2="Flat Classifier",
                                cmap="viridis",
                                save_path=None,
                                dpi=600):
    """
    Plot two confusion matrices side-by-side without normalization.
    """
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
    })

    cm1 = np.array(cm1)
    cm2 = np.array(cm2)

    labels = ["no dementia", "very mild", "mild", "moderate"]

    # Common color scale for fair comparison
    vmax = max(cm1.max(), cm2.max())

    fig, axes = plt.subplots(1, 2, figsize=(12, 12), constrained_layout=True)

    for ax, cm, title in zip(axes, [cm1, cm2], [title1, title2]):
        im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=vmax)

        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)

        # Annotate counts
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "black" if cm[i, j] > vmax * 0.5 else "white"
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color=color, fontsize=9)

    # Shared colorbar
    # fig.colorbar(im, ax=axes, fraction=0.046, pad=0.02)

    # Save for LaTeX paper if requested
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    plt.show()