import matplotlib.pyplot as plt
import os
import random
from PIL import Image

dataset_path = "dataset/Combined Dataset/train"

classes = os.listdir(dataset_path)

plt.figure(figsize=(12, 8))

for i, class_name in enumerate(classes):

    class_path = os.path.join(dataset_path, class_name)

    images = os.listdir(class_path)

    image_name = random.choice(images)

    image_path = os.path.join(class_path, image_name)

    img = Image.open(image_path)

    plt.subplot(2, 2, i + 1)
    plt.imshow(img, cmap="gray")
    plt.title(class_name)
    plt.axis("off")

plt.tight_layout()
plt.show()