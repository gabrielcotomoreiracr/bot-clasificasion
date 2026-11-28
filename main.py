import os
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Folder where main.py is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Load the model and labels
model_path = os.path.join(base_dir, "keras_model.h5")
labels_path = os.path.join(base_dir, "labels.txt")

model = load_model(model_path, compile=False)

with open(labels_path, "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines() if line.strip()]

# List of rocket images to test (inside the same folder as main.py)
image_files = [
    "artemis.jpg",
    "Atlas LV-3B.jpg",
    "Little Joe II.jpg",
    "Little Joe.jpg",
    "Mercury-Redstone.jpg",
    "saturno1.jpg",
    "saturnov.jpg",
]

size = (224, 224)

for file_name in image_files:
    image_path = os.path.join(base_dir, file_name)
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

    image = Image.open(image_path).convert("RGB")
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data[0] = normalized_image_array

    prediction = model.predict(data, verbose=0)
    index = np.argmax(prediction)

    raw_label = class_names[index]
    clean_label = raw_label[2:].strip() if len(raw_label) > 2 and raw_label[1] == " " else raw_label
    confidence_score = prediction[0][index]

    print("Image:", file_name)
    print("Class:", clean_label)
    print("Confidence Score:", round(float(confidence_score), 4))
    print("-" * 35)