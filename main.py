import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from visualization import visualize_attention
from embeddings import get_embeddings, load_model
from similarity import similarity
from tokenizer_utils import (
    explain_tokenization,
    load_tokenizer,
    tokenize_texts,
)

def main():
    tokenizer = load_tokenizer()
    model = load_model()
    model.eval()
    ml_model = LogisticRegression(max_iter=1000)


    df = pd.read_csv("data/synthetic_movie_reviews.csv")
    print(df.head())
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    X = get_embeddings(texts, tokenizer, model)

    print(f"Embeddings: {X.shape}")
    print(f"Labels: {len(labels)}")

    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, stratify=labels, random_state=42)

    print(X_train.shape, X_test.shape)
    print(len(y_train), len(y_test))

    ml_model.fit(X_train, y_train)
    y_prediction = ml_model.predict(X_test)

    report = classification_report(y_test, y_prediction)
    print(report)

    f1 = f1_score(y_test, y_prediction, average="macro")
    print(f"F1-score: {f1}")

    with open("baseline_results.txt", "w", encoding="utf-8") as file:
        file.write(report)
        file.write(f"\nMacro F1: {f1:.3f}\n")

if __name__ == "__main__":
    main()

