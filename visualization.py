import matplotlib.pyplot as plt
from tokenizer_utils import load_tokenizer
import seaborn as sns
import numpy as np

tokenizer = load_tokenizer()

def visualize_attention(tokens, attention, layer=0, head=0):
    # Получаем attention матрицу
    attn = attention[layer][0, head]

    # Получаем токены для подписей
    token_list = tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])

    # Рисуем heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        attn.cpu().numpy(),
        xticklabels=token_list,
        yticklabels=token_list,
        cmap='viridis',
        cbar=True
    )
    plt.title(f'Attention - Layer {layer}, Head {head}')
    plt.xlabel('Keys')
    plt.ylabel('Queries')
    plt.tight_layout()
    plt.savefig(f'attention_layer{layer}_head{head}.png')
    plt.show()

