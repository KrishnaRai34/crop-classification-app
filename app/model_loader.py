import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image

# ==============================
# CONFIG
# ==============================
MODEL_PATH = r"C:\Users\krishnanand.rai\Desktop\crop-classification-app\crop_resnet50_balanced_10_sept.h5"
IMG_SIZE = (224, 224)

# ==============================
# Load model & class labels
# ==============================
model = load_model(MODEL_PATH)

# Load class indices mapping (from training generator)
# During training, class indices are stored in train_gen.class_indices
# Save them to a JSON after training if not already saved
import json
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

# Reverse mapping: idx → class_name
idx_to_class = {v: k for k, v in class_indices.items()}

# ==============================
# Prediction for a single image
# ==============================
def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = model.predict(x)
    pred_class = np.argmax(preds, axis=1)[0]
    class_name = idx_to_class[pred_class]
    confidence = float(np.max(preds))

    return {"class": class_name, "confidence": confidence}

# ==============================
# Prediction for all images in a folder
# ==============================
def predict_folder(folder_path):
    results = []
    for fname in os.listdir(folder_path):
        if fname.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(folder_path, fname)
            pred = predict_image(img_path)
            results.append({"file": fname, **pred})
    return results

# ==============================
# Example usage
# ==============================
if __name__ == "__main__":
    test_image = r"E:\crop_claasification_cnn\test_image_for_model\IMG_20220924_151055__01.jpg"
    print("Single Image Prediction:", predict_image(test_image))