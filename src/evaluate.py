import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Dataset configuration
TEST_DIR = "dataset/Combined Dataset/test"
IMG_SIZE = 128
BATCH_SIZE = 32

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = test_dataset.class_names

# Normalize images
normalization_layer = tf.keras.layers.Rescaling(1./255)

test_dataset = test_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

# Load trained model
model = tf.keras.models.load_model(
    "models/best_model.keras"
)

# Evaluate model
loss, accuracy = model.evaluate(test_dataset)

print("\nTest Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)

# Generate predictions
y_pred_prob = model.predict(test_dataset)
y_pred = np.argmax(y_pred_prob, axis=1)

# Actual labels
y_true = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for images, labels in test_dataset
])

# Classification report
print("\nClassification Report:\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print(report)

with open("results/classification_report.txt", "w") as f:
    f.write(report)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Alzheimer's MRI Classification - Confusion Matrix")

plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()

print("Evaluation completed!")