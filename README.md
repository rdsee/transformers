# Movie Review Sentiment Analysis with DistilBERT

An educational project covering tokenization, embeddings, attention, sentiment classification, and model comparison.

## Dataset

The project uses `data/synthetic_movie_reviews.csv`, with `text` and `label` columns. The current dataset has two classes: `negative` and `positive`.

## Project Structure

- `main.py` — Day 4 and Day 5 functions, plus the Day 6 model comparison. It passes the fine-tuned model's predictions to the error analysis module.
- `error_analysis.py` — counts false positives and false negatives and writes the Day 7 report.
- `app.py` — FastAPI app that accepts text and returns a prediction from the fine-tuned model.
- `inference.py` — model loading and prediction functions.
- `embeddings.py` — DistilBERT loading and CLS embedding extraction.
- `tokenizer_utils.py` — tokenizer loading and text tokenization.
- `sentiment_dataset.py` — PyTorch Dataset used for fine-tuning.
- `train_epoch.py`, `evaluation.py` — one training epoch and model evaluation.
- `fileread.py` — reads the dataset and prepares labels.
- `visualization.py`, `similarity.py` — attention visualization and embedding similarity from earlier days.
- `data/` — source CSV dataset.
- `fine_tuned_model/` — saved fine-tuned model weights and tokenizer.
- `baseline_model.pkl` — saved Logistic Regression baseline.

## Installation

From the project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Transformers may download the base DistilBERT checkpoint from Hugging Face on the first run.

## Run the Model Comparison and Error Analysis

```powershell
python main.py
```

The normal run uses the saved models and does not fine-tune the model again. It requires `baseline_model.pkl` and the `fine_tuned_model/` directory.

If the baseline file is missing, create it once with:

```powershell
python -c "from main import run_day4_baseline; run_day4_baseline()"
```

To intentionally fine-tune the model again:

```powershell
python -c "from main import run_day5_finetuning; run_day5_finetuning()"
```

This command trains the model and overwrites the contents of `fine_tuned_model/`.

## Generated Results

Running `main.py` creates or updates:

- `comparison_results.txt` — baseline and fine-tuned model metrics;
- `confusion_matrix_finetuned.png` — confusion matrix for the fine-tuned model;
- `error_analysis.txt` — error counts and False Positive / False Negative examples;
- `baseline_results.txt` and `fine_tuned_results.txt` — results from the corresponding training stages.

The current validation set has 8 examples. These metrics are useful for the exercise, but they do not show how the model would perform on a large real-world review dataset.

## FastAPI Demo

FastAPI and Uvicorn are listed in `requirements.txt`. Start the API from the project directory:

```powershell
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs`, select `POST /predict`, and send a JSON request such as `{"text": "Great movie!"}`. The app loads the saved model from `fine_tuned_model/`; it does not train the model when it starts.

## Dependencies

The main dependencies are listed in `requirements.txt`: Transformers, PyTorch, NumPy, scikit-learn, Matplotlib, Seaborn, Pandas, FastAPI, and Uvicorn.
