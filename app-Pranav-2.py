from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import base64
import logging

# Initialize app
app = Flask(__name__)
CORS(app)  # Enable CORS
logging.basicConfig(level=logging.INFO)

# Load model
model = tf.keras.models.load_model("model.h5")
expected_input_shape = model.input_shape[1:4]  # (28, 28, 1) or (32, 32, 3) etc.

def preprocess(image_data):
    try:
        # Convert image
        image = Image.open(io.BytesIO(image_data)).convert("L" if expected_input_shape[2] == 1 else "RGB")
        image = image.resize((expected_input_shape[0], expected_input_shape[1]))

        # Convert to numpy array
        image = np.array(image)

        # Invert image if model expects white-on-black (optional)
        if expected_input_shape[2] == 1:  # grayscale model
            image = 255 - image  # Invert if your training set used white digits on black background

        # Normalize and reshape
        image = image / 255.0
        if expected_input_shape[2] == 1:
            image = image.reshape(1, expected_input_shape[0], expected_input_shape[1], 1)
        else:
            image = image.reshape(1, expected_input_shape[0], expected_input_shape[1], 3)

        return image
    except Exception as e:
        logging.error("Error in preprocessing: %s", str(e))
        raise ValueError("Image preprocessing failed.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "No image data received."}), 400

        data_url = data["image"]
        header, encoded = data_url.split(",", 1)
        image_data = base64.b64decode(encoded)

        # Preprocess and predict
        img = preprocess(image_data)
        prediction = model.predict(img, verbose=0)
        digit = int(np.argmax(prediction))

        return jsonify({"prediction": digit})

    except Exception as e:
        logging.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
