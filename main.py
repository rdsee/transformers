from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

from config import ENG_MODEL
from embeddings import get_embeddings, load_model
from evaluation import evaluate
from error_analysis import analyze_errors
from fileread import label_ids, labels, texts
from inference import load_baseline_model, predict_baseline, predict_fine_tuned
from sentiment_dataset import SentimentDataset
from tokenizer_utils import load_tokenizer
from train_epoch import train_epoch


def get_split_indices():
    indices = list(range(len(texts)))
    return train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=label_ids,
    )


def run_day4_baseline():
    """Обучает baseline один раз и сохраняет Logistic Regression."""
    tokenizer = load_tokenizer()
    embedding_model = load_model()
    embedding_model.eval()

    embeddings = get_embeddings(texts, tokenizer, embedding_model)
    train_indices, val_indices = get_split_indices()

    X_train = embeddings[train_indices]
    X_val = embeddings[val_indices]
    y_train = [labels[index] for index in train_indices]
    y_val = [labels[index] for index in val_indices]

    baseline_model = LogisticRegression(max_iter=1000)
    baseline_model.fit(X_train, y_train)
    predictions = baseline_model.predict(X_val)

    joblib.dump(baseline_model, "baseline_model.pkl")

    report = classification_report(y_val, predictions, zero_division=0)
    macro_f1 = f1_score(y_val, predictions, average="macro")
    print(report)
    print(f"Macro F1: {macro_f1:.3f}")

    with open("baseline_results.txt", "w", encoding="utf-8") as file:
        file.write(report)
        file.write(f"\nMacro F1: {macro_f1:.3f}\n")


def run_day5_finetuning():
    """Дообучает классификатор и сохраняет его в fine_tuned_model/."""
    tokenizer = load_tokenizer()
    train_indices, val_indices = get_split_indices()

    train_texts = [texts[index] for index in train_indices]
    val_texts = [texts[index] for index in val_indices]
    train_labels = [label_ids[index] for index in train_indices]
    val_labels = [label_ids[index] for index in val_indices]

    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)
    print("Данные готовы к обучению")
    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")

    model = AutoModelForSequenceClassification.from_pretrained(
        ENG_MODEL,
        num_labels=len(set(label_ids)),
    )
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    num_epochs = 3
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_acc, val_f1 = evaluate(model, val_loader, device)

        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")
        print(f"Val F1: {val_f1:.4f}")
        print("-" * 50)

    model.save_pretrained("./fine_tuned_model")
    tokenizer.save_pretrained("./fine_tuned_model")

    with open("fine_tuned_results.txt", "w", encoding="utf-8") as file:
        file.write(f"Final Validation F1: {val_f1:.4f}\n")
        file.write(f"Final Validation Accuracy: {val_acc:.4f}\n")


def run_day6_comparison():
    """Загружает сохранённые модели и сравнивает их на validation-части."""
    if not Path("fine_tuned_model").exists():
        raise FileNotFoundError(
            "Не найдена папка fine_tuned_model. Сначала запустите run_day5_finetuning()."
        )
    if not Path("baseline_model.pkl").exists():
        raise FileNotFoundError(
            "Не найден baseline_model.pkl. Один раз запустите run_day4_baseline()."
        )

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_ft = AutoModelForSequenceClassification.from_pretrained("./fine_tuned_model")
    tokenizer_ft = AutoTokenizer.from_pretrained("./fine_tuned_model")
    model_ft.eval()

    baseline_model = load_baseline_model("baseline_model.pkl")
    tokenizer = load_tokenizer()
    embedding_model = load_model()
    embedding_model.eval()

    _, val_indices = get_split_indices()
    val_texts = [texts[index] for index in val_indices]
    val_labels = [label_ids[index] for index in val_indices]

    preds_ft = predict_fine_tuned(val_texts, model_ft, tokenizer_ft)
    y_pred_ft = [prediction["prediction"] for prediction in preds_ft]
    analyze_errors(val_texts, val_labels, y_pred_ft)

    preds_baseline = predict_baseline(
        val_texts,
        baseline_model,
        embedding_model,
        tokenizer,
    )

    label_to_id = {"negative": 0, "positive": 1}
    y_pred_baseline = [label_to_id[prediction["prediction"]] for prediction in preds_baseline]

    id_to_label = {0: "negative", 1: "positive"}
    for text, ft_prediction, baseline_prediction in zip(
        val_texts, preds_ft, preds_baseline
    ):
        ft_label = id_to_label[ft_prediction["prediction"]]
        baseline_label = baseline_prediction["prediction"]
        print(f"\nТекст: {text}")
        print(f"Fine-tuned: {ft_label} (probs: {ft_prediction['probabilities']})")
        print(f"Baseline: {baseline_label}")
        print(f"Совпадают: {ft_label == baseline_label}")

    print("\n=== Fine-tuned Model ===")
    print(classification_report(val_labels, y_pred_ft, zero_division=0))
    f1_ft = f1_score(val_labels, y_pred_ft, average="macro")
    acc_ft = accuracy_score(val_labels, y_pred_ft)

    print("=== Baseline Model ===")
    print(classification_report(val_labels, y_pred_baseline, zero_division=0))
    f1_baseline = f1_score(val_labels, y_pred_baseline, average="macro")
    acc_baseline = accuracy_score(val_labels, y_pred_baseline)

    confusion = confusion_matrix(val_labels, y_pred_ft)
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - Fine-tuned Model")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig("confusion_matrix_finetuned.png")
    plt.close()

    improvement = (
        f"{(f1_ft - f1_baseline) / f1_baseline * 100:.2f}%"
        if f1_baseline != 0
        else "N/A (baseline F1 is 0)"
    )
    print("\n=== Сравнение ===")
    print(f"Fine-tuned F1: {f1_ft:.4f}, Accuracy: {acc_ft:.4f}")
    print(f"Baseline F1: {f1_baseline:.4f}, Accuracy: {acc_baseline:.4f}")
    print(f"Изменение F1 относительно baseline: {improvement}")

    with open("comparison_results.txt", "w", encoding="utf-8") as file:
        file.write("=== Сравнение моделей ===\n\n")
        file.write(f"Fine-tuned Model:\n  F1 (macro): {f1_ft:.4f}\n")
        file.write(f"  Accuracy: {acc_ft:.4f}\n")
        file.write(f"\nBaseline Model:\n  F1 (macro): {f1_baseline:.4f}\n")
        file.write(f"  Accuracy: {acc_baseline:.4f}\n")
        file.write(f"\nИзменение F1 относительно baseline: {improvement}\n")


def main():
    run_day6_comparison()


if __name__ == "__main__":
    main()
