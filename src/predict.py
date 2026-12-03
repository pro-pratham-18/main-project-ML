import tensorflow as tf
import numpy as np
import sys

IMG_SIZE = 128

CLASS_NAMES = [
    "Mild Impairment",
    "Moderate Impairment",
    "No Impairment",
    "Very Mild Impairment"
]

def predict_image(image_path):
    model = tf.keras.models.load_model("models/best_model.keras")

    img = tf.keras.utils.load_img(
        image_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index] * 100

    print("\nPrediction:", CLASS_NAMES[predicted_index])
    print("Confidence:", round(float(confidence), 2), "%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path>")
    else:
        predict_image(sys.argv[1])