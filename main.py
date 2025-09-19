import os
import numpy as np
import json
from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

# ==============================
# CONFIG
# ==============================
MODEL_PATH = "model/crop_resnet50_balanced_10_sept.h5"   # keep your model inside a folder `model/`
CLASS_INDICES_PATH = "model/class_indices.json"
IMG_SIZE = (224, 224)

# ==============================
# Load model & class labels (once, when app starts)
# ==============================
model = load_model(MODEL_PATH)

with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

# Reverse mapping: idx → class_name
idx_to_class = {v: k for k, v in class_indices.items()}

# ==============================
# FastAPI app
# ==============================
app = FastAPI()

@app.get("/")
def home():
    return {"message": "🌾 Crop Classification API is running 🚀"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    contents = await file.read()
    temp_file = "temp.jpg"
    with open(temp_file, "wb") as f:
        f.write(contents)

    # Preprocess image
    img = image.load_img(temp_file, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    # Predict
    preds = model.predict(x)
    pred_class = np.argmax(preds, axis=1)[0]
    class_name = idx_to_class[pred_class]
    confidence = float(np.max(preds))

    # Clean up
    os.remove(temp_file)

    return {"class": class_name, "confidence": round(confidence, 4)}
