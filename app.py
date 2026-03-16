from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import base64
import re

app = Flask(__name__)
model = tf.keras.models.load_model("model.h5")

def preprocess(image_data):
    image = Image.open(io.BytesIO(image_data)).convert("L").resize((28, 28))
    image = np.array(image)
    image = 255 - image  # Invert colors
    image = image / 255.0
    image = image.reshape(1, 28, 28, 1)
    return image

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data_url = request.json["image"]
    header, encoded = data_url.split(",", 1)
    image_data = base64.b64decode(encoded)
    img = preprocess(image_data)
    prediction = model.predict(img)
    digit = int(np.argmax(prediction))
    return jsonify({"prediction": digit})

if __name__ == "__main__":
    app.run(debug=True)
