from fastapi import FastAPI
from pydantic import BaseModel

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from inference import predict_fine_tuned


app = FastAPI()
MODEL_DIR = "./fine_tuned_model"
model_ft = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
tokenizer_ft = AutoTokenizer.from_pretrained(MODEL_DIR)
model_ft.eval()
label_map = {0: "Negative", 1: "Positive"}


class PredictionRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: PredictionRequest):
    result = predict_fine_tuned(request.text, model_ft, tokenizer_ft)[0]
    predicted_id = result["prediction"]
    probabilities = result["probabilities"]

    return {
        "prediction": label_map[predicted_id],
        "probabilities": {
            label_map[class_id]: float(probability)
            for class_id, probability in enumerate(probabilities)
        },
    }
