import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = "models/fruit_classifier.h5"
CLASS_NAMES_PATH = "models/class_names.txt"
IMG_PATH = "C:\\Users\\user\\Desktop\\fruit classifier\\sample image\\test_fruit1.jpg"
IMG_SIZE = (100, 100)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found. First run train.py")

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError("class_names.txt not found. First run train.py")

if not os.path.exists(IMG_PATH):
    raise FileNotFoundError(f"Image not found: {IMG_PATH}")

model = load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

img = image.load_img(IMG_PATH, target_size=IMG_SIZE)
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
predicted_index = np.argmax(prediction)
predicted_label = class_names[predicted_index]
confidence = float(np.max(prediction)) * 100

print(f"Predicted Fruit: {predicted_label}")
print(f"Confidence: {confidence:.2f}%")