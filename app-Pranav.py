from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf
import cv2
import base64
import io

app = Flask(__name__)
model = tf.keras.models.load_model("model.h5")


def center_and_pad(digit_img):
    h, w = digit_img.shape

    # Skip if width or height is 0 (invalid image)
    if w == 0 or h == 0:
        return None

    canvas = np.zeros((28, 28), dtype=np.uint8)

    if h > w:
        new_h = 20
        new_w = max(1, int(w * (20 / h)))
    else:
        new_w = 20
        new_h = max(1, int(h * (20 / w)))

    digit_resized = cv2.resize(digit_img, (new_w, new_h))
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = digit_resized

    return canvas



def preprocess(image_data):
    image = Image.open(io.BytesIO(image_data)).convert("L")
    img = np.array(image)

    img = 255 - img
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda cnt: cv2.boundingRect(cnt)[0])

    digits = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < 100:
            continue
        digit = img[y:y+h, x:x+w]
        digit = center_and_pad(digit)
        if digit is None:
         continue
        
        digit = digit.astype("float32") / 255.0
        digits.append(digit)

    return digits


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data_url = request.json["image"]
        header, encoded = data_url.split(",", 1)
        image_data = base64.b64decode(encoded)
        digits = preprocess(image_data)

        if not digits:
            return jsonify({"error": "No digits found"})

        predictions = []
        for digit in digits:
            digit = digit.reshape(1, 28, 28, 1)
            pred = model.predict(digit, verbose=0)
            predictions.append(str(np.argmax(pred)))

        return jsonify({"predictions": predictions})
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/upload_image", methods=["POST"])
def upload_image():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file uploaded."})

        file = request.files['image']
        image_data = file.read()

        digits = preprocess(image_data)

        if not digits:
            return jsonify({"error": "No digits found in the uploaded image."})

        predictions = []
        for digit in digits:
            digit = digit.reshape(1, 28, 28, 1)
            pred = model.predict(digit, verbose=0)
            predictions.append(str(np.argmax(pred)))

        return jsonify({"predictions": predictions})
    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)
