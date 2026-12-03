import torch

from embeddings import get_embeddings, load_model
from similarity import similarity
from tokenizer_utils import (
    explain_tokenization,
    load_tokenizer,
    tokenize_texts,
)


def main():
    # День 1, задача 2: загружаем токенизатор.
    tokenizer = load_tokenizer()
    print(f"Размер словаря: {tokenizer.vocab_size}")
    print(f"Максимальная длина модели: {tokenizer.model_max_length}")

    # День 1, задача 3: токенизируем один текст без тензора.
    text = "This movie was absolutely amazing!"
    encoded_text = tokenizer(text)
    print(f"Токенизированный текст: {encoded_text}")

    input_ids = encoded_text["input_ids"]
    print(f"Количество токенов: {len(input_ids)}")
    print(f"Декодировано: {tokenizer.decode(input_ids)}")

    # День 1, задача 4: обрабатываем несколько текстов одним батчем.
    batch_texts = [
        "This movie was great!",
        "Terrible movie, waste of time.",
    ]
    batch = tokenize_texts(batch_texts, tokenizer)
    print(f"Размер батча: {batch['input_ids'].shape}")
    print(f"Attention mask:\n{batch['attention_mask']}")

    # День 1, задача 5: смотрим специальные токены и тензорный формат.
    print(f"CLS token: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})")
    print(f"SEP token: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})")
    print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")

    single = tokenizer(text, return_tensors="pt")
    print(f"Input IDs: {single['input_ids']}")
    print(f"Decoded: {tokenizer.decode(single['input_ids'][0])}")

    # День 1, задача 6: показываем токены и их ID.
    explain_tokenization("Transformers are amazing!", tokenizer)

    # День 2, задача 1: загружаем ту же модель и включаем режим оценки.
    model = load_model()
    model.eval()
    print(model)

    # День 2, задача 2: получаем hidden states для одного текста.
    model_inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**model_inputs)

    print(type(outputs))
    print(f"Форма hidden states: {outputs.last_hidden_state.shape}")

    cls_embedding = outputs.last_hidden_state[:, 0, :]
    print(f"Форма CLS embedding: {cls_embedding.shape}")
    print(f"Первые 5 значений CLS embedding: {cls_embedding[0][:5]}")

    # День 2, задачи 3–4: получаем эмбеддинги для списка текстов.
    texts = [
        "This movie was absolutely amazing!",
        "Terrible movie, waste of time.",
        "Pretty good, I liked it.",
        "Boring and too long.",
    ]
    embeddings = get_embeddings(texts, tokenizer, model)
    print(f"Форма эмбеддингов: {embeddings.shape}")
    print("Ожидаемая форма для четырёх текстов DistilBERT: (4, 768)")

    # День 2, задача 5: сравниваем похожие и разные тексты.
    similar_score = similarity("Great movie!", "Amazing film!", tokenizer, model)
    different_score = similarity("Great movie!", "Terrible film!", tokenizer, model)
    print(f"Сходство похожих текстов: {similar_score:.3f}")
    print(f"Сходство разных текстов: {different_score:.3f}")


if __name__ == "__main__":
    main()
