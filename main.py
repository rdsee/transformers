from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split

from embeddings import get_embeddings, load_model
from fileread import label_ids, labels, texts
from sentiment_dataset import SentimentDataset
from tokenizer_utils import load_tokenizer

import torch
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import DataLoader

from train_epoch import train_epoch
from evaluation import evaluate

from config import ENG_MODEL


def main():
    tokenizer = load_tokenizer()

    # День 4: baseline на замороженных эмбеддингах.
    embedding_model = load_model()
    embedding_model.eval()

    embeddings = get_embeddings(texts, tokenizer, embedding_model)
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    baseline_model = LogisticRegression(max_iter=1000)
    baseline_model.fit(X_train, y_train)
    predictions = baseline_model.predict(X_test)

    report = classification_report(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    print(report)
    print(f"Macro F1: {macro_f1:.3f}")

    with open("baseline_results.txt", "w", encoding="utf-8") as file:
        file.write(report)
        file.write(f"\nMacro F1: {macro_f1:.3f}\n")

    # День 5: подготовка данных для fine-tuning.
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        label_ids,
        test_size=0.2,
        random_state=42,
        stratify=label_ids,
    )

    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)

    print("данные готовы к обучению")
    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")

    num_labels = len(set(label_ids))

    model = AutoModelForSequenceClassification.from_pretrained(
        ENG_MODEL,
        num_labels=num_labels
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    num_epochs = 3

    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_acc, val_f1 = evaluate(model, val_loader, device)

        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'Train Loss: {train_loss:.4f}')
        print(f'Val Accuracy: {val_acc:.4f}')
        print(f'Val F1: {val_f1:.4f}')
        print('-' * 50)

    model.save_pretrained('./fine_tuned_model')
    tokenizer.save_pretrained('./fine_tuned_model')

    with open('fine_tuned_results.txt', 'w') as f:
        f.write(f'Final Validation F1: {val_f1:.4f}\n')
        f.write(f'Final Validation Accuracy: {val_acc:.4f}\n')

if __name__ == "__main__":
    main()
