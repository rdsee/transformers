import numpy as np
import torch
from transformers import AutoModel

from config import ENG_MODEL
from tokenizer_utils import tokenize_texts


def load_model(model_name=ENG_MODEL):
    """Загружает базовую модель для получения hidden states."""
    return AutoModel.from_pretrained(
        model_name,
        output_attentions=True
    )


def get_embeddings(texts, tokenizer, model, batch_size=32):
    """Возвращает CLS-эмбеддинг для каждого текста в списке."""
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        tokens = tokenize_texts(batch_texts, tokenizer)

        with torch.no_grad():
            outputs = model(**tokens)

        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings.cpu().numpy())

    return np.vstack(all_embeddings)
