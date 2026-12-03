import os
import matplotlib.pyplot as plt

train_dir = "dataset/Combined Dataset/train"

classes = sorted(os.listdir(train_dir))

class_counts = []

for class_name in classes:

    class_path = os.path.join(train_dir, class_name)

    if os.path.isdir(class_path):

        count = len([
            file for file in os.listdir(class_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        class_counts.append(count)

        print(f"{class_name}: {count} images")


# Plot class distribution

plt.figure(figsize=(10, 6))

plt.bar(classes, class_counts)

plt.title("Alzheimer's MRI Dataset - Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()