"""Extra figure for the report: confusion matrices of the two best classifiers.
Uses the saved models and the same split as notebook 03 (random_state = 42).
Run from the project root:  python scripts/make_report_figures.py"""
import json, os, sys
sys.path.append(os.path.abspath("."))
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from src.data_utils import load_raw_data, clean_data, classification_frame, split_classification

df = clean_data(load_raw_data(verbose=False), verbose=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
for ax, target, labels in [(axes[0], "Gear_Type", ["Automatic", "Manual"]),
                           (axes[1], "Options", ["Standard", "Semi Full", "Full"])]:
    info = json.load(open(f"models/classifier_{target.lower()}_info.json"))
    model = joblib.load(f"models/{info['file']}")
    data = classification_frame(df, target)
    _, X_te, _, y_te = split_classification(data, info["features"], target)
    pred = model.predict(X_te)
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred, labels=labels), display_labels=labels).plot(
        ax=ax, colorbar=False, cmap="BuGn", values_format="d")
    ax.set_title(f"{target} – {info['model_name']} (macro F1 = {f1_score(y_te, pred, average='macro'):.3f})", fontsize=10)
plt.tight_layout()
plt.savefig("reports/figures/report_best_confusion.png", dpi=170, bbox_inches="tight")
print("saved reports/figures/report_best_confusion.png")
