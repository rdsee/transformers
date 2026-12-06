import torch
from visualization import visualize_attention
from embeddings import get_embeddings, load_model
from similarity import similarity
from tokenizer_utils import (
    explain_tokenization,
    load_tokenizer,
    tokenize_texts,
)


def main():
    # День 1: токенизация
    tokenizer = load_tokenizer()

    # Задача 2: параметры токенизатора
    print(f"Размер словаря: {tokenizer.vocab_size}")
    print(f"Максимальная длина модели: {tokenizer.model_max_length}")

    # Задача 3: токенизация и декодирование одного текста
    text = "This movie was absolutely amazing!"
    encoded_text = tokenizer(text)
    print(f"Токенизированный текст: {encoded_text}")

    input_ids = encoded_text["input_ids"]
    print(f"Количество токенов: {len(input_ids)}")
    print(f"Декодировано: {tokenizer.decode(input_ids)}")

    # Задача 4: токенизация батча
    batch_texts = [
        "This movie was great!",
        "Terrible movie, waste of time.",
    ]

    batch = tokenize_texts(batch_texts, tokenizer)
    print(f"Размер батча: {batch['input_ids'].shape}")
    print(f"Attention mask:\n{batch['attention_mask']}")

    # Задача 5: специальные токены и тензорный формат
    print(f"CLS token: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})")
    print(f"SEP token: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})")
    print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")

    single = tokenizer(text, return_tensors="pt")
    print(f"Input IDs: {single['input_ids']}")
    print(f"Decoded: {tokenizer.decode(single['input_ids'][0])}")

    # Задача 6: объяснение разбиения текста на токены
    explain_tokenization("Transformers are amazing!", tokenizer)

    # День 2: hidden states и эмбеддинги
    model = load_model()
    model.eval()
    print(model)

    # Задача 2: hidden states для одного текста
    text_for_hidden_states = "The amazing movie won many awards"
    model_inputs = tokenizer(text_for_hidden_states, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**model_inputs)

    print(type(outputs))
    print(f"Форма hidden states: {outputs.last_hidden_state.shape}")

    cls_embedding = outputs.last_hidden_state[:, 0, :]
    print(f"Форма CLS embedding: {cls_embedding.shape}")
    print(f"Первые 5 значений CLS embedding: {cls_embedding[0][:5]}")

    # Задачи 3–4: эмбеддинги для нескольких текстов
    texts_for_embeddings = [
        "This movie was absolutely amazing!",
        "Terrible movie, waste of time.",
        "Pretty good, I liked it.",
        "Boring and too long.",
    ]
    embeddings = get_embeddings(texts_for_embeddings, tokenizer, model)
    print(f"Форма эмбеддингов: {embeddings.shape}")
    print("Ожидаемая форма для четырёх текстов DistilBERT: (4, 768)")

    # Задача 5: сходство текстов
    similar_score = similarity("Great movie!", "Amazing film!", tokenizer, model)
    different_score = similarity("Great movie!", "Terrible film!", tokenizer, model)
    print(f"Сходство похожих текстов: {similar_score:.3f}")
    print(f"Сходство разных текстов: {different_score:.3f}")

    # День 3: Attention-матрицы и визуализация
    attention_text = "This movie was absolutely terrible and I hated it"
    attention_tokens = tokenizer(attention_text, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**attention_tokens)

    print(type(outputs.attentions))
    print(f'Количество слоёв: {len(outputs.attentions)}')
    print(f'Форма attention для слоя 0: {outputs.attentions[0].shape}')

    attention = outputs.attentions[0]
    print(f'Attention shape: {attention.shape}')

    # Для первого батча, первой головы
    attn_single = attention[0, 0]
    print(f'Single head shape: {attn_single.shape}')

    # #visualation
    visualize_attention(attention_tokens, outputs.attentions, layer=0, head=0)
    #
    # # Средний слой
    visualize_attention(attention_tokens, outputs.attentions, layer=3, head=0)

    # Последний слой
    visualize_attention(attention_tokens, outputs.attentions, layer=5, head=0)

    # for head in range(12):
    #     visualize_attention(attention_tokens, outputs.attentions, layer=0, head=head)

if __name__ == "__main__":
    main()

