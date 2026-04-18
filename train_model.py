import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from keras.models import Sequential
from keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Dense,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling2D
)
from keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from keras.utils import image_dataset_from_directory
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# =========================================================
#                CONFIGURATION SECTION
# =========================================================
DATASET_PATH = "dataset/asl_alphabet_train"
IMG_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 20
SEED = 42

print("\n==============================")
print("   ASL MODEL TRAINING STARTED")
print("==============================\n")

# =========================================================
#                DATA LOADING
# =========================================================
train_ds = image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

print(f"\n✅ Total Classes Found: {num_classes}")
print(f"📂 Class Labels: {class_names}")

# Save labels
os.makedirs("model", exist_ok=True)
np.save("model/asl_labels.npy", np.array(class_names))

# Normalize datasets
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    .shuffle(1000)
    .prefetch(AUTOTUNE)
)

val_ds = (
    val_ds
    .map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    .prefetch(AUTOTUNE)
)

# =========================================================
#                MODEL ARCHITECTURE
# =========================================================
print("\n🧠 Building CNN Model...\n")

model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    Conv2D(32, 3, activation="relu", padding="same"),
    MaxPooling2D(),

    Conv2D(64, 3, activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(128, 3, activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(),

    GlobalAveragePooling2D(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================================================
#                CALLBACKS
# =========================================================
checkpoint_path = "model/best_asl_model.keras"

callbacks = [
    ModelCheckpoint(
        checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1
    )
]

# =========================================================
#                TRAINING
# =========================================================
print("\n🚀 Training Started...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =========================================================
#                EVALUATION
# =========================================================
print("\n📊 Evaluating Model...\n")

val_loss, val_accuracy = model.evaluate(val_ds)
print(f"\n🎯 Final Validation Accuracy: {val_accuracy * 100:.2f}%")
print(f"📉 Final Validation Loss: {val_loss:.4f}")

# =========================================================
#                CONFUSION MATRIX
# =========================================================
print("\n📌 Generating Confusion Matrix...\n")

y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("model/confusion_matrix.png")
plt.show()

# =========================================================
#                CLASSIFICATION REPORT
# =========================================================
print("\n📄 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# =========================================================
#                TRAINING GRAPHS
# =========================================================
print("\n📈 Plotting Accuracy & Loss Graphs...\n")

# Accuracy Graph
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.savefig("model/accuracy_graph.png")
plt.show()

# Loss Graph
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.savefig("model/loss_graph.png")
plt.show()

# =========================================================
#                SAVE FINAL MODEL
# =========================================================
model.save("model/asl_model.keras")

print("\n==============================")
print("   ✅ TRAINING COMPLETED")
print("==============================")
print("🏆 Best model saved at:", checkpoint_path)
print("📁 Graphs & Confusion matrix saved in model folder")
