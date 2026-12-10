import joblib
import torch

from embeddings import get_embeddings


def load_baseline_model(model_path="baseline_model.pkl"):
    return joblib.load(model_path)


def predict_fine_tuned(texts, model, tokenizer):
    if isinstance(texts, str):
        texts = [texts]

    predictions = []

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )

        with torch.no_grad():
            outputs = model(**inputs)

        probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()

        predictions.append(
            {
                "text": text,
                "prediction": prediction,
                "probabilities": probabilities[0].cpu().numpy(),
            }
        )

    return predictions


def predict_baseline(texts, baseline_model, embedding_model, tokenizer):
    if isinstance(texts, str):
        texts = [texts]

    embeddings = get_embeddings(texts, tokenizer, embedding_model)
    predictions = baseline_model.predict(embeddings)
    probabilities = (
        baseline_model.predict_proba(embeddings)
        if hasattr(baseline_model, "predict_proba")
        else None
    )

    results = []
    for index, text in enumerate(texts):
        results.append(
            {
                "text": text,
                "prediction": str(predictions[index]),
                "probabilities": (
                    probabilities[index] if probabilities is not None else None
                ),
            }
        )

    return results
