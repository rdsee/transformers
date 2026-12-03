from tokenizer_utils import (
    explain_tokenization,
    load_tokenizer,
    tokenize_texts,
)


def main():
    tokenizer = load_tokenizer()
    print(f"Размер словаря: {tokenizer.vocab_size}")
    print(f"Максимальная длина: {tokenizer.model_max_length}")

    text = "This movie was absolutely amazing!"
    encoded = tokenizer(text)
    print(f"Encoded text: {encoded}")

    input_ids = encoded["input_ids"]
    print(f"Количество токенов: {len(input_ids)}")
    print(f"Декодировано: {tokenizer.decode(input_ids)}")

    texts = [
        "This movie was great!",
        "Terrible movie, waste of time.",
    ]
    batch = tokenize_texts(texts, tokenizer)
    print(f"Shape: {batch['input_ids'].shape}")
    print(f"Attention mask:\n{batch['attention_mask']}")

    print(f"CLS token: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})")
    print(f"SEP token: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})")
    print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")

    single = tokenizer(text, return_tensors="pt")
    print(f"Input IDs: {single['input_ids']}")
    print(f"Decoded: {tokenizer.decode(single['input_ids'][0])}")

    explain_tokenization("Transformers are amazing!", tokenizer)


if __name__ == "__main__":
    main()
