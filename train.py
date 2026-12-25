"""Train the classifier, print the results on unseen tweets and save the model."""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, classification_report  # noqa: E402

from model import LABELS, always_most_common, build, load_split, score  # noqa: E402

MODEL_FILE = "model.joblib"

if __name__ == "__main__":
    x_train, x_test, y_train, y_test = load_split()
    print(f"Training on {len(x_train):,} tweets, testing on {len(x_test):,}\n")

    baseline = always_most_common().fit(x_train, y_train)
    model = build().fit(x_train, y_train)
    print("Always guess the most common class:", score(baseline, x_test, y_test))
    print("This model:                        ", score(model, x_test, y_test), "\n")
    print(classification_report(y_test, model.predict(x_test), target_names=list(LABELS.values())))

    fig, ax = plt.subplots(figsize=(6.4, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, x_test, y_test, normalize="true", values_format=".0%", cmap="Blues", colorbar=False, ax=ax,
        display_labels=["hate", "offensive", "neither"],
    )
    ax.set(xlabel="Model says", ylabel="People said", title="Share of each true class")
    fig.tight_layout()
    fig.savefig("docs/confusion_matrix.png", dpi=150)

    joblib.dump(model, MODEL_FILE)
    print(f"Saved {MODEL_FILE} and docs/confusion_matrix.png")
