import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from sklearn.preprocessing import label_binarize, StandardScaler

# ======================================
# 1. DATA LOADING (USING VALIDATION SPLIT)
# ======================================

DATASET_PATH = "dataset/asl_alphabet_train"

IMAGE_SIZE = (32, 32)   # Smaller for faster SVM
BATCH_SIZE = 32
EPOCHS = 5              # Keep small for comparison

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

# Normalize
train_ds = train_ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))
val_ds = val_ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))

# ======================================
# 2. PREPARE DATA FOR ANN & SVM
# ======================================

X_train, y_train = [], []
X_val, y_val = [], []

for images, labels in train_ds:
    X_train.append(images.numpy())
    y_train.append(labels.numpy())

for images, labels in val_ds:
    X_val.append(images.numpy())
    y_val.append(labels.numpy())

X_train = np.concatenate(X_train)
y_train = np.concatenate(y_train)

X_val = np.concatenate(X_val)
y_val = np.concatenate(y_val)

# Flatten images
X_train_flat = X_train.reshape(len(X_train), -1)
X_val_flat = X_val.reshape(len(X_val), -1)

# ======================================
# 3. CNN MODEL
# ======================================

cnn_model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining CNN...")
start = time.time()
cnn_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=1)
cnn_time = time.time() - start

cnn_pred = cnn_model.predict(val_ds)
cnn_classes = np.argmax(cnn_pred, axis=1)

# ======================================
# 4. ANN MODEL
# ======================================

ann_model = keras.Sequential([
    layers.Dense(512, activation='relu', input_shape=(X_train_flat.shape[1],)),
    layers.Dense(256, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

ann_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining ANN...")
start = time.time()
ann_model.fit(X_train_flat, y_train, epochs=EPOCHS,
              validation_data=(X_val_flat, y_val), verbose=1)
ann_time = time.time() - start

ann_pred = ann_model.predict(X_val_flat)
ann_classes = np.argmax(ann_pred, axis=1)

# ======================================
# 5. SVM MODEL
# ======================================

print("\nTraining SVM...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_val_scaled = scaler.transform(X_val_flat)

svm_model = SVC(kernel='rbf', probability=True)

start = time.time()
svm_model.fit(X_train_scaled, y_train)
svm_time = time.time() - start

svm_pred = svm_model.predict_proba(X_val_scaled)
svm_classes = np.argmax(svm_pred, axis=1)

# ======================================
# 6. CONFUSION MATRICES
# ======================================

models = {
    "CNN": cnn_classes,
    "ANN": ann_classes,
    "SVM": svm_classes
}

for name, preds in models.items():
    cm = confusion_matrix(y_val, preds)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.title(f"{name} Confusion Matrix")
    plt.show()

# ======================================
# 7. METRIC COMPARISON
# ======================================

metrics = {}

metrics["CNN"] = {
    "Accuracy": accuracy_score(y_val, cnn_classes),
    "Precision": precision_score(y_val, cnn_classes, average='macro'),
    "Recall": recall_score(y_val, cnn_classes, average='macro'),
    "F1": f1_score(y_val, cnn_classes, average='macro'),
    "Time": cnn_time
}

metrics["ANN"] = {
    "Accuracy": accuracy_score(y_val, ann_classes),
    "Precision": precision_score(y_val, ann_classes, average='macro'),
    "Recall": recall_score(y_val, ann_classes, average='macro'),
    "F1": f1_score(y_val, ann_classes, average='macro'),
    "Time": ann_time
}

metrics["SVM"] = {
    "Accuracy": accuracy_score(y_val, svm_classes),
    "Precision": precision_score(y_val, svm_classes, average='macro'),
    "Recall": recall_score(y_val, svm_classes, average='macro'),
    "F1": f1_score(y_val, svm_classes, average='macro'),
    "Time": svm_time
}

print("\nModel Comparison:")
for model in metrics:
    print(model, metrics[model])

# ======================================
# 8. BAR GRAPHS
# ======================================

model_names = list(metrics.keys())

plt.bar(model_names, [metrics[m]["Accuracy"] for m in model_names])
plt.title("Accuracy Comparison")
plt.show()

plt.bar(model_names, [metrics[m]["Precision"] for m in model_names])
plt.title("Precision Comparison")
plt.show()

plt.bar(model_names, [metrics[m]["Recall"] for m in model_names])
plt.title("Recall Comparison")
plt.show()

plt.bar(model_names, [metrics[m]["F1"] for m in model_names])
plt.title("F1 Score Comparison")
plt.show()

plt.bar(model_names, [metrics[m]["Time"] for m in model_names])
plt.title("Training Time Comparison (seconds)")
plt.show()

# ======================================
# 9. ROC CURVES
# ======================================

y_val_bin = label_binarize(y_val, classes=range(num_classes))

def plot_roc(model_pred, model_name):
    fpr, tpr, _ = roc_curve(y_val_bin.ravel(), model_pred.ravel())
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.2f})")

plt.figure()
plot_roc(cnn_pred, "CNN")
plot_roc(ann_pred, "ANN")
plot_roc(svm_pred, "SVM")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()
