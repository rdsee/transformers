from transformers import AutoTokenizer

from config import MAX_LENGTH, ENG_MODEL


def load_tokenizer(model_name=ENG_MODEL):
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_texts(texts, tokenizer, max_length=MAX_LENGTH):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def explain_tokenization(text, tokenizer):
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.convert_tokens_to_ids(tokens)

    print(f"Исходный текст: {text}")
    print(f"Токены: {tokens}")
    print(f"IDs: {ids}")
    print(f"Количество: {len(tokens)}")
