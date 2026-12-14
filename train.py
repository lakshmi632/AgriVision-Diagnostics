"""Train a tomato and potato leaf disease classifier (MobileNetV2)."""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

DATA = Path("PlantVillage-Dataset/raw/color")
CROPS = ("Tomato", "Potato")
SIZE, BATCH, SEED = 224, 32, 42

classes = sorted(d.name for d in DATA.iterdir() if d.name.startswith(CROPS))
paths, labels = [], []
for i, name in enumerate(classes):
    for f in (DATA / name).iterdir():
        if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            paths.append(str(f))
            labels.append(i)
print(f"{len(paths)} images, {len(classes)} classes")

# 70% train, 15% validation, 15% test
x_train, x_rest, y_train, y_rest = train_test_split(
    paths, labels, test_size=0.3, stratify=labels, random_state=SEED)
x_val, x_test, y_val, y_test = train_test_split(
    x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED)


def load(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3,
                             expand_animations=False)
    return tf.image.resize(img, (SIZE, SIZE)), label


def dataset(x, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=SEED)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)


train = dataset(x_train, y_train, shuffle=True)
val, test = dataset(x_val, y_val), dataset(x_test, y_test)

layers = tf.keras.layers
if "--baseline" in sys.argv:  # small CNN from scratch, for comparison
    small = tf.keras.Sequential([layers.Input((SIZE, SIZE, 3)), layers.Rescaling(1 / 255)])
    for filters in (32, 64, 128):
        small.add(layers.Conv2D(filters, 3, activation="relu"))
        small.add(layers.MaxPooling2D())
    small.add(layers.GlobalAveragePooling2D())
    small.add(layers.Dense(len(classes), activation="softmax"))
    small.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    small.fit(train, validation_data=val, epochs=10)
    pred = small.predict(test).argmax(axis=1)
    print(classification_report(y_test, pred, target_names=classes, digits=3))
    sys.exit()

base = tf.keras.applications.MobileNetV2(
    input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input((SIZE, SIZE, 3))
x = layers.RandomFlip()(inputs)
x = layers.RandomRotation(0.15)(x)
x = layers.RandomZoom(0.15)(x)
x = layers.RandomContrast(0.2)(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)  # keeps batch-norm statistics frozen
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

weights = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_train)
class_weight = dict(enumerate(weights))


def fit(lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
    model.fit(train, validation_data=val, epochs=epochs,
              class_weight=class_weight, callbacks=[stop])


fit(1e-3, 8)  # stage 1: train the new top layer
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
fit(1e-5, 5)  # stage 2: fine-tune the last layers

pred = model.predict(test).argmax(axis=1)
print(classification_report(y_test, pred, target_names=classes, digits=3))
print(confusion_matrix(y_test, pred))

model.save("model.keras")
Path("classes.json").write_text(json.dumps(classes))
