from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import traceback
import os
import uuid

app = Flask(__name__)
CORS(app)

MODEL_PATH = "skin_cancer_mobilenet_final.keras"

print("⏳ Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded")

CLASS_NAMES = [
    "Actinic Keratosis",
    "Basal Cell Carcinoma",
    "Benign Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Nevus",
    "Squamous Cell Carcinoma",
    "Vascular Lesion",
    "Seborrheic Keratosis"
]

IMG_SIZE = 224
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/")
def home():
    return "Skin Cancer Detection API is running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        filename = f"{uuid.uuid4()}.jpg"
        path = os.path.join(UPLOAD_DIR, filename)
        file.save(path)

        img = preprocess_image(path)
        preds = model.predict(img)[0]
        idx = int(np.argmax(preds))

        return jsonify({
            "prediction": CLASS_NAMES[idx],
            "confidence": round(float(preds[idx]) * 100, 2)
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
