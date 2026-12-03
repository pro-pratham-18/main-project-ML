import tensorflow as tf
import numpy as np

from flask import Flask, render_template, request
from pathlib import Path
from werkzeug.utils import secure_filename
from io import BytesIO

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load trained model
model = tf.keras.models.load_model("models/best_model.keras")

IMG_SIZE = 128

CLASS_NAMES = [
    "Mild Impairment",
    "Moderate Impairment",
    "No Impairment",
    "Very Mild Impairment"
]

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Please select an image."

        else:
            file = request.files["image"]

            if file.filename == "":
                error = "No image selected."

            else:
                try:
                    filename = secure_filename(file.filename)

                    img = tf.keras.utils.load_img(
                        BytesIO(file.read()),
                        target_size=(IMG_SIZE, IMG_SIZE)
                    )

                    img_array = tf.keras.utils.img_to_array(img)
                    img_array = img_array / 255.0
                    img_array = np.expand_dims(img_array, axis=0)

                    predictions = model.predict(img_array, verbose=0)

                    predicted_index = np.argmax(predictions[0])

                    prediction = CLASS_NAMES[predicted_index]

                    confidence = round(
                        float(predictions[0][predicted_index]) * 100,
                        2
                    )

                except Exception:
                    error = "Unable to process this image. Please upload a valid image."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)