"""Test on your own photos: field_photos/<class name from classes.json>/*.jpg"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report

classes = json.loads(Path("classes.json").read_text())
model = tf.keras.models.load_model("model.keras")
true, pred = [], []
for i, name in enumerate(classes):
    for f in Path("field_photos", name).glob("*"):
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB").resize((224, 224))
        x = np.array(img, dtype="float32")[None]
        true.append(i)
        pred.append(int(model.predict(x, verbose=0).argmax()))
if not true:
    raise SystemExit("No photos found in field_photos/")
print(classification_report(true, pred, labels=sorted(set(true + pred)),
      target_names=[classes[i] for i in sorted(set(true + pred))], zero_division=0))
