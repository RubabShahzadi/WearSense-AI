
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from data_loader import load_dataset, DATA_DIR


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def main():

    print("WEARSENSE AI - RANDOM FOREST BASELINE")
    print("=" * 50)

    # Load official train/test splits
    X_train, y_train, _ = load_dataset("train")
    X_test, y_test, _ = load_dataset("test")

    # Activity labels
    labels_df = pd.read_csv(
        DATA_DIR / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["activity_id", "activity_name"]
    )

    label_map = dict(zip(
        labels_df["activity_id"],
        labels_df["activity_name"]
    ))

    class_names = [
        label_map[i]
        for i in sorted(label_map)
    ]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Features:", X_train.shape[1])

    # Initialize Random Forest
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
        class_weight=None
    )

    print("\nTraining Random Forest model...")
    model.fit(X_train, y_train)

    print("Training completed!")

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted"
    )
    recall = recall_score(
        y_test, y_pred, average="weighted"
    )
    f1 = f1_score(
        y_test, y_pred, average="weighted"
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 40)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # Detailed classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            zero_division=0
        )
    )

    # Save classification report
    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "random_forest_classification_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(label_map)
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted Activity")
    plt.ylabel("Actual Activity")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "random_forest_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save feature importance
    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    }).sort_values(
        by="importance",
        ascending=False
    )

    importance.to_csv(
        RESULTS_DIR / "random_forest_feature_importance.csv",
        index=False
    )

    # Plot top 20 features
    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=importance.head(20),
        x="importance",
        y="feature"
    )

    plt.title("Top 20 Random Forest Feature Importances")
    plt.xlabel("Feature Importance")
    plt.ylabel("Sensor Feature")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "random_forest_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save model
    model_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(model, model_path)

    # Save summary metrics
    metrics = {
        "model": "Random Forest",
        "n_estimators": 300,
        "random_state": 42,
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "features": X_train.shape[1],
        "accuracy": float(accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1)
    }

    with open(
        RESULTS_DIR / "random_forest_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved outputs:")
    print("- models/random_forest.joblib")
    print("- results/random_forest_metrics.json")
    print("- results/random_forest_classification_report.csv")
    print("- results/random_forest_confusion_matrix.png")
    print("- results/random_forest_feature_importance.csv")
    print("- results/random_forest_feature_importance.png")

    print("\nRandom Forest experiment completed!")


if __name__ == "__main__":
    main()
