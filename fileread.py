import pandas as pd

df = pd.read_csv("data/synthetic_movie_reviews.csv")
label_to_id = {"negative": 0, "positive": 1}
texts = df["text"].tolist()
labels = df["label"].tolist()

label_ids = df["label"].map(label_to_id).tolist()