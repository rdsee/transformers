import pandas as pd


LABEL_NAMES = {0: "negative", 1: "positive"}


def analyze_errors(texts, true_labels, predicted_labels, output_path="error_analysis.txt"):
    """Summarize false positives and false negatives for the fine-tuned model."""
    test_data = pd.DataFrame(
        {
            "text": texts,
            "true_label": true_labels,
            "pred_label": predicted_labels,
        }
    )

    errors = test_data[test_data["true_label"] != test_data["pred_label"]].copy()
    false_positives = errors[
        (errors["pred_label"] == 1) & (errors["true_label"] == 0)
    ]
    false_negatives = errors[
        (errors["pred_label"] == 0) & (errors["true_label"] == 1)
    ]

    print(f"Всего ошибок: {len(errors)}")
    print(f"False Positives: {len(false_positives)}")
    print(f"False Negatives: {len(false_negatives)}")

    error_lengths = errors["text"].str.len()
    mean_error_length = error_lengths.mean() if not errors.empty else 0
    mean_text_length = test_data["text"].str.len().mean()
    print(f"Средняя длина ошибочных текстов: {mean_error_length:.0f}")
    print(f"Средняя длина всех текстов: {mean_text_length:.0f}")

    if len(false_negatives) > len(false_positives):
        observation = "На этой выборке модель чаще пропускала positive-тексты."
    elif len(false_positives) > len(false_negatives):
        observation = "На этой выборке модель чаще ошибочно называла negative-тексты positive."
    else:
        observation = "На этой выборке количество False Positive и False Negative одинаково."

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("=== АНАЛИЗ ОШИБОК FINE-TUNED МОДЕЛИ ===\n\n")
        file.write(f"Всего проверочных текстов: {len(test_data)}\n")
        file.write(f"Всего ошибок: {len(errors)}\n")
        file.write(f"False Positives: {len(false_positives)}\n")
        file.write(f"False Negatives: {len(false_negatives)}\n")
        file.write(f"Средняя длина ошибочных текстов: {mean_error_length:.0f}\n")
        file.write(f"Средняя длина всех текстов: {mean_text_length:.0f}\n")

        for title, error_rows in (
            ("FALSE POSITIVES", false_positives),
            ("FALSE NEGATIVES", false_negatives),
        ):
            print(f"\n=== {title} ===")
            file.write(f"\n=== {title} ===\n")
            for _, row in error_rows.head(5).iterrows():
                true_name = LABEL_NAMES[int(row["true_label"])]
                pred_name = LABEL_NAMES[int(row["pred_label"])]
                print(f"\nТекст: {row['text'][:100]}...")
                print(f"Истинный класс: {true_name}; предсказан: {pred_name}")
                file.write(f"\nТекст: {row['text']}\n")
                file.write(f"Истинный класс: {true_name}; предсказан: {pred_name}\n")

        file.write(f"\n=== НАБЛЮДЕНИЕ ===\n{observation}\n")

    print(f"\nАнализ ошибок сохранён в {output_path}")
