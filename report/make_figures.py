"""Generate the report/presentation figures that are not produced by the notebooks.

Usage (from the repository root):
    python report/make_figures.py

Outputs PNG files in report/figures/:
- fig_samples.png          one test image per class (from test_images/)
- fig_augmentation.png     an image and 7 random augmentations (same layers as training)
- fig_cnn_architecture.png block diagram of the custom CNN
- fig_tl_architecture.png  block diagram of the transfer-learning model
- fig_deployment.png       deployment architecture (browser -> Flask -> TF Serving)
- fig_f1_comparison.png    per-class F1-score, custom CNN vs EfficientNetB0 (test set)
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)

# Palette (validated reference categorical slots 1-2, text inks, surfaces)
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SOFT_BLUE, SOFT_ORANGE, SOFT_GRAY = "#e3eefb", "#fdeadf", "#f2f2f2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.relpath(path, ROOT))


def sample_images():
    files = sorted(glob.glob(os.path.join(ROOT, "test_images", "*.png")))
    fig, axes = plt.subplots(1, len(files), figsize=(13, 1.9))
    for ax, f in zip(axes, files):
        ax.imshow(Image.open(f).convert("RGB"), interpolation="nearest")
        ax.set_title(os.path.basename(f)[3:-4], fontsize=10, color=TEXT)
        ax.axis("off")
    fig.suptitle("CIFAR-10: one 32×32 test image per class", fontsize=12, y=1.08, color=TEXT)
    save(fig, "fig_samples.png")


def augmentation():
    import keras
    from keras import layers

    keras.utils.set_random_seed(3)
    aug = keras.Sequential([layers.RandomFlip("horizontal"),
                            layers.RandomTranslation(0.1, 0.1),
                            layers.RandomZoom(0.1)])
    img = np.array(Image.open(os.path.join(ROOT, "test_images", "07_horse.png")).convert("RGB"))
    fig, axes = plt.subplots(1, 8, figsize=(13, 1.9))
    axes[0].imshow(img, interpolation="nearest")
    axes[0].set_title("original", fontsize=10, fontweight="bold")
    for i, ax in enumerate(axes[1:], 1):
        out = aug(img[None].astype("float32"), training=True)[0].numpy()
        ax.imshow(np.clip(out, 0, 255).astype("uint8"), interpolation="nearest")
        ax.set_title(f"augmented {i}", fontsize=10, color=MUTED)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Data augmentation (training only): horizontal flip, ±10% shift, ±10% zoom",
                 fontsize=12, y=1.08)
    save(fig, "fig_augmentation.png")


def block(ax, x, y, w, h, title, subtitle="", fill=SOFT_GRAY, edge=GRID):
    """Rounded box with a bold title and an optional (multi-line) muted subtitle."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, linewidth=1.2))
    n_sub = subtitle.count("\n") + 1 if subtitle else 0
    title_y = y + h / 2 + 0.14 * n_sub
    ax.text(x + w / 2, title_y, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT)
    if subtitle:
        ax.text(x + w / 2, title_y - 0.2, subtitle, ha="center", va="top", fontsize=9,
                color=MUTED, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color=MUTED, linewidth=1.2))


def chain(ax, stages, widths, h, gap):
    """Draw boxes left to right joined by arrows; return the total width."""
    x = 0
    for i, ((title, sub, fill), w) in enumerate(zip(stages, widths)):
        block(ax, x, 0, w, h, title, sub, fill=fill)
        if i:
            arrow(ax, x - gap + 0.03, h / 2, x - 0.03, h / 2)
        x += w + gap
    return x - gap


def legend_swatches(ax, x, y, items):
    """Colored squares + labels, right-aligned ending at x."""
    for label, color in reversed(items):
        t = ax.text(x, y, label, ha="right", va="center", fontsize=9, color=MUTED)
        ax.figure.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        ax.add_patch(FancyBboxPatch((bb.x0 - 0.3, y - 0.09), 0.18, 0.18, boxstyle="round,pad=0,rounding_size=0.03",
                                    facecolor=color, edgecolor=GRID))
        x = bb.x0 - 0.55


def cnn_architecture():
    stages = [
        ("Input", "32×32×3", SOFT_GRAY),
        ("Augment", "train only", SOFT_GRAY),
        ("Rescale", "÷ 255", SOFT_GRAY),
        ("Block 1", "2× Conv 32\nBN · ReLU\nPool · Drop 0.2", SOFT_BLUE),
        ("Block 2", "2× Conv 64\nBN · ReLU\nPool · Drop 0.3", SOFT_BLUE),
        ("Block 3", "2× Conv 128\nBN · ReLU\nPool · Drop 0.4", SOFT_BLUE),
        ("Flatten", "2,048", SOFT_GRAY),
        ("Dense 128", "ReLU\nDrop 0.5", SOFT_ORANGE),
        ("Dense 10", "softmax", SOFT_ORANGE),
    ]
    widths = [1.25, 1.35, 1.25, 1.75, 1.75, 1.75, 1.25, 1.45, 1.35]
    h, gap = 1.6, 0.34
    fig, ax = plt.subplots(figsize=(14, 3.0))
    total = chain(ax, stages, widths, h, gap)
    x = 0
    for w, shape in zip(widths, ["", "", "", "→ 16×16×32", "→ 8×8×64", "→ 4×4×128", "", "", ""]):
        if shape:
            ax.text(x + w / 2, -0.18, shape, ha="center", va="top", fontsize=9, color=MUTED)
        x += w + gap
    ax.text(0, h + 0.4, "Custom CNN (VGG-style) · 552,362 parameters", fontsize=12, fontweight="bold")
    ax.set_xlim(-0.1, total + 0.1)
    ax.set_ylim(-0.7, h + 0.8)
    ax.axis("off")
    legend_swatches(ax, total, h + 0.42, [("convolution + pooling", SOFT_BLUE),
                                         ("fully connected", SOFT_ORANGE)])
    save(fig, "fig_cnn_architecture.png")


def tl_architecture():
    stages = [
        ("Input", "32×32×3", SOFT_GRAY),
        ("Augment", "train only", SOFT_GRAY),
        ("Resize", "→ 128×128", SOFT_GRAY),
        ("EfficientNetB0", "ImageNet weights\nstage 1: frozen\nstage 2: fine-tuned", SOFT_BLUE),
        ("Global pool", "→ 1,280", SOFT_GRAY),
        ("Dropout", "0.3", SOFT_GRAY),
        ("Dense 10", "softmax\n(new head)", SOFT_ORANGE),
    ]
    widths = [1.4, 1.5, 1.5, 2.6, 1.6, 1.35, 1.6]
    h, gap = 1.6, 0.36
    fig, ax = plt.subplots(figsize=(14, 2.9))
    total = chain(ax, stages, widths, h, gap)
    ax.text(0, h + 0.4, "Transfer-learning model · 4.06 M parameters (12,810 trainable in stage 1)",
            fontsize=12, fontweight="bold")
    ax.set_xlim(-0.1, total + 0.1)
    ax.set_ylim(-0.3, h + 0.8)
    ax.axis("off")
    legend_swatches(ax, total, h + 0.42, [("pre-trained base", SOFT_BLUE), ("new layer", SOFT_ORANGE)])
    save(fig, "fig_tl_architecture.png")


def deployment():
    fig, ax = plt.subplots(figsize=(14, 3.3))
    h = 1.5
    boxes = [  # x, width, title, subtitle, fill
        (0.0, 2.6, "Browser", "upload 1-20\nimages", SOFT_GRAY),
        (4.6, 3.0, "Flask app", "crop · resize 32×32\nbatch request", SOFT_BLUE),
        (9.6, 3.2, "TF Serving 2.21", "REST API\nport 8501", SOFT_ORANGE),
        (14.4, 2.6, "SavedModel", "cifar10/1\nEfficientNetB0", SOFT_GRAY),
    ]
    for x, w, t, sub, fill in boxes:
        block(ax, x, 0, w, h, t, sub, fill=fill)
    # forward arrows (upper) and answers (lower) with labels outside the boxes
    for (x1, w1, *_), (x2, *_), up, down in [(boxes[0], boxes[1], "images", "predictions"),
                                             (boxes[1], boxes[2], "JSON batch", "10 probabilities\nper image")]:
        a, b = x1 + w1 + 0.08, x2 - 0.08
        arrow(ax, a, h * 0.7, b, h * 0.7)
        arrow(ax, b, h * 0.3, a, h * 0.3)
        ax.text((a + b) / 2, h * 0.7 + 0.1, up, ha="center", va="bottom", fontsize=8.5, color=MUTED)
        ax.text((a + b) / 2, h * 0.3 - 0.1, down, ha="center", va="top", fontsize=8.5, color=MUTED)
    a, b = boxes[2][0] + boxes[2][1] + 0.08, boxes[3][0] - 0.08
    arrow(ax, a, h / 2, b, h / 2)
    ax.text((a + b) / 2, h / 2 + 0.1, "loads", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.add_patch(FancyBboxPatch((4.3, -0.85), 13.0, h + 1.55, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor="none", edgecolor=MUTED, linewidth=1, linestyle=(0, (4, 3))))
    ax.text(4.5, h + 0.42, "One Docker container on Render (free plan), built from the GitHub repository",
            fontsize=9.5, color=MUTED)
    ax.set_xlim(-0.2, 17.5)
    ax.set_ylim(-1.05, h + 0.9)
    ax.axis("off")
    save(fig, "fig_deployment.png")


def f1_comparison():
    # Test-set F1-scores from notebooks 03 and 04
    cnn = {"airplane": .8706, "automobile": .9444, "bird": .7883, "cat": .7061, "deer": .8251,
           "dog": .7804, "frog": .8470, "horse": .8948, "ship": .9284, "truck": .9216}
    eff = {"airplane": .9640, "automobile": .9727, "bird": .9645, "cat": .8960, "deer": .9555,
           "dog": .9164, "frog": .9692, "horse": .9659, "ship": .9786, "truck": .9665}
    order = sorted(CLASSES, key=lambda c: eff[c] - cnn[c], reverse=True)  # biggest gain first
    y = np.arange(len(order))
    bh = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.barh(y - bh / 2 - 0.02, [cnn[c] for c in order], height=bh, color=BLUE, label="Custom CNN (85.1% acc.)")
    ax.barh(y + bh / 2 + 0.02, [eff[c] for c in order], height=bh, color=ORANGE,
            label="EfficientNetB0 fine-tuned (95.5% acc.)")
    for i, c in enumerate(order):
        ax.text(1.005, i, f"+{(eff[c] - cnn[c]) * 100:.1f}", va="center", fontsize=9.5, color=TEXT)
    ax.text(1.005, -0.95, "gain\n(points)", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("F1-score on the test set (axis starts at 0.6)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.set_title("Transfer learning helps most on the hardest classes (animals)",
                 loc="left", fontsize=12.5, fontweight="bold", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9.5)
    save(fig, "fig_f1_comparison.png")


if __name__ == "__main__":
    sample_images()
    augmentation()
    cnn_architecture()
    tl_architecture()
    deployment()
    f1_comparison()
