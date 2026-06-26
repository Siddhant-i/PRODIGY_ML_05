
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from sklearn.metrics import confusion_matrix
    TF_AVAILABLE = True
except:
    TF_AVAILABLE = False
    print("tensorflow or sklearn not found, skipping confusion matrix")

HISTORY_FILE = "model/training_history.json"
model  = "model/food_model.keras"
data_sets = "dataset"
CALORIE_CSV  = "calorie_data.csv"

foodclis = ["pizza", "hamburger", "sushi", "fried_rice", "ice_cream","chicken_wings", "pancakes", "waffles", "samosa","bibimbap", "pasta", "donuts"]
imageratio = (224, 224)

def graph1_training_curves():
    print("Making Graph 1: Training Accuracy & Loss Curves...")

    if not os.path.exists(HISTORY_FILE):
        print("  WARNING: training_history.json not found!")
        print("  Run train_model.py first to generate this file.")
        print("  Showing DEMO data instead...\n")

        # fake data for demo purposes so graph still shows
        epochs = list(range(1, 21))
        train_acc = [0.12, 0.25, 0.38, 0.48, 0.55, 0.61, 0.65, 0.69, 0.72,
                     0.74, 0.76, 0.78, 0.80, 0.81, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88]
        val_acc   = [0.10, 0.22, 0.34, 0.44, 0.51, 0.57, 0.61, 0.65, 0.68,
                     0.70, 0.72, 0.73, 0.75, 0.76, 0.77, 0.78, 0.79, 0.80, 0.80, 0.81]
        train_loss = [2.5, 2.1, 1.8, 1.6, 1.4, 1.25, 1.15, 1.05, 0.98, 0.92,
                      0.87, 0.83, 0.79, 0.76, 0.73, 0.71, 0.69, 0.67, 0.65, 0.64]
        val_loss   = [2.6, 2.2, 1.9, 1.7, 1.5, 1.35, 1.25, 1.15, 1.08, 1.02,
                      0.97, 0.93, 0.90, 0.87, 0.85, 0.83, 0.82, 0.81, 0.80, 0.79]
    else:
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
        epochs     = list(range(1, len(history["accuracy"]) + 1))
        train_acc  = history["accuracy"]
        val_acc    = history["val_accuracy"]
        train_loss = history["loss"]
        val_loss   = history["val_loss"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Progress Over Epochs", fontsize=16, fontweight="bold", y=1.02)
    ax1 = axes[0]
    ax1.plot(epochs, train_acc, color="#2196F3", linewidth=2.5, marker="o", markersize=4, label="Train Accuracy")
    ax1.plot(epochs, val_acc,   color="#FF5722", linewidth=2.5, marker="s", markersize=4, label="Val Accuracy",   linestyle="--")
    ax1.set_title("Accuracy", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=10)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.fill_between(epochs, train_acc, val_acc, alpha=0.08, color="blue")

    best_epoch = int(np.argmax(val_acc))
    ax1.annotate(
        f"Best: {val_acc[best_epoch]:.2f}",
        xy=(epochs[best_epoch], val_acc[best_epoch]),
        xytext=(epochs[best_epoch] + 1, val_acc[best_epoch] - 0.08),
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red", fontsize=9
    )

    ax2 = axes[1]
    ax2.plot(epochs, train_loss, color="#4CAF50", linewidth=2.5, marker="o", markersize=4, label="Train Loss")
    ax2.plot(epochs, val_loss,   color="#9C27B0", linewidth=2.5, marker="s", markersize=4, label="Val Loss",   linestyle="--")
    ax2.set_title("Loss", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("graph1_training_curves.png", dpi=120, bbox_inches="tight")
    print("  Saved: graph1_training_curves.png")
    plt.show()
    
def graph2_calorie_comparison():
    print("Making Graph 2: Calorie Comparison by Food...")

    if not os.path.exists(CALORIE_CSV):
        print("  calorie_data.csv not found, skipping this graph")
        return

    df = pd.read_csv(CALORIE_CSV)
    df = df.sort_values("calories_per_serving", ascending=True)

    fig, ax = plt.subplots(figsize=(13, 7))

    x      = np.arange(len(df))
    width  = 0.38

    bars1 = ax.barh(x - width/2, df["calories_per_100g"],    width, label="Per 100g",      color="#FF8A65", edgecolor="white", linewidth=0.7)
    bars2 = ax.barh(x + width/2, df["calories_per_serving"],  width, label="Per Serving",   color="#42A5F5", edgecolor="white", linewidth=0.7)

    for bar in bars1:
        w = bar.get_width()
        ax.text(w + 5, bar.get_y() + bar.get_height()/2, f"{int(w)}", va="center", fontsize=8, color="#555")

    for bar in bars2:
        w = bar.get_width()
        ax.text(w + 5, bar.get_y() + bar.get_height()/2, f"{int(w)}", va="center", fontsize=8, color="#555")

    ax.set_yticks(x)
    ax.set_yticklabels([name.replace("_", " ").title() for name in df["food_name"]], fontsize=11)
    ax.set_xlabel("Calories (kcal)", fontsize=12)
    ax.set_title("Calorie Content: Per 100g vs Per Serving", fontsize=15, fontweight="bold", pad=15)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(True, axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # color zones
    ax.axvline(300, color="orange", linestyle=":", alpha=0.5, linewidth=1.5, label="_nolegend_")
    ax.text(302, -0.7, "300 kcal", color="orange", fontsize=8, va="bottom")

    plt.tight_layout()
    plt.savefig("graph2_calorie_comparison.png", dpi=120, bbox_inches="tight")
    print("  Saved: graph2_calorie_comparison.png")
    plt.show()

def graph3_confusion_matrix():
    print("Making Graph 3: Confusion Matrix...")

    if not TF_AVAILABLE:
        print("  tensorflow/sklearn not available, showing demo matrix instead")
        _demo_confusion_matrix()
        return
    if not os.path.exists(model):
        print("  model/food_model.keras not found. Showing demo confusion matrix.")
        _demo_confusion_matrix()
        return

    val_path = os.path.join(data_sets, "val")
    if not os.path.exists(val_path):
        print("  dataset/val folder not found. Showing demo confusion matrix.")
        _demo_confusion_matrix()
        return
    print("  Loading model and running predictions on validation set...")
    model = tf.keras.models.load_model(model)

    val_gen = ImageDataGenerator(rescale=1.0/255).flow_from_directory(
        val_path,
        target_size = imageratio,
        batch_size  = 32,
        classes     = foodclis,
        class_mode  = "categorical",
        shuffle     = False
    )
    preds      = model.predict(val_gen, verbose=1)
    y_pred     = np.argmax(preds, axis=1)
    y_true     = val_gen.classes

    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion_matrix(cm, foodclis)


def _demo_confusion_matrix():
    np.random.seed(7)
    n = len(foodclis)
    cm = np.zeros((n, n), dtype=int)
    for i in range(n):
        correct    = np.random.randint(35, 55)
        cm[i, i]   = correct
        wrong_total = 60 - correct
        wrong_classes = [j for j in range(n) if j != i]
        for j in np.random.choice(wrong_classes, size=min(4, len(wrong_classes)), replace=False):
            cm[i, j] = np.random.randint(1, wrong_total // 3 + 1)
    _plot_confusion_matrix(cm, foodclis, title_suffix=" (DEMO)")


def _plot_confusion_matrix(cm, class_names, title_suffix=""):
    cm_norm = cm.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1     
    cm_norm = cm_norm / row_sums

    labels = [name.replace("_", "\n").title() for name in class_names]

    fig, ax = plt.subplots(figsize=(13, 11))

    sns.heatmap(
        cm_norm,
        annot = True,
        fmt = ".2f",
        cmap  = "YlOrRd",
        xticklabels= labels,
        yticklabels= labels,
        linewidths = 0.5,
        linecolor  = "white",
        ax         = ax,
        vmin=0, vmax=1,
        cbar_kws   = {"label": "Proportion"}
    )

    ax.set_xlabel("Predicted Label",  fontsize=13, labelpad=10)
    ax.set_ylabel("True Label",       fontsize=13, labelpad=10)
    ax.set_title(f"Confusion Matrix — Per-Class Accuracy{title_suffix}", fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(axis="both", labelsize=8)

    plt.tight_layout()
    plt.savefig("graph3_confusion_matrix.png", dpi=120, bbox_inches="tight")
    print("  Saved: graph3_confusion_matrix.png")
    plt.show()

def main():

    print(" FOOD CALORIE PROJECT - ALL GRAPHS")
    
if __name__ == "__main__":
    main()