import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Dense, Conv2D, MaxPooling2D,
                                      Flatten, Dropout, BatchNormalization)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
 
# ── 1. LOAD DATASET ──────────────────────────────────────────
# MNIST: 60,000 training images + 10,000 test images
# Each image is 28x28 pixels, grayscale (0–255)
(X_train, y_train), (X_test, y_test) = mnist.load_data()
 
print(f'Training samples : {X_train.shape[0]}')
print(f'Test samples     : {X_test.shape[0]}')
print(f'Image shape      : {X_train.shape[1:]}')   # (28, 28)
 
# ── 2. PRE-PROCESS DATA ──────────────────────────────────────
# Reshape: add channel dimension for CNN (28,28) -> (28,28,1)
X_train = X_train.reshape(-1, 28, 28, 1)
X_test  = X_test.reshape(-1, 28, 28, 1)
 
# Normalise pixel values from [0,255] to [0.0,1.0]
X_train = X_train.astype('float32') / 255.0
X_test  = X_test.astype('float32')  / 255.0
 
# One-hot encode labels: 3 -> [0,0,0,1,0,0,0,0,0,0]
y_train_ohe = to_categorical(y_train, num_classes=10)
y_test_ohe  = to_categorical(y_test,  num_classes=10)
 
# ── 3. VISUALISE SAMPLE DIGITS ───────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].squeeze(), cmap='gray')
    ax.set_title(f'Label: {y_train[i]}')
    ax.axis('off')
plt.suptitle('Sample MNIST Digits', fontsize=13)
plt.tight_layout()
plt.show()
 
# ── 4. BUILD CNN MODEL ───────────────────────────────────────
# Convolutional Neural Network – best for image pattern learning
model = Sequential([
    # Block 1: Detect low-level features (edges, curves)
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    BatchNormalization(),           # stabilise training
    MaxPooling2D((2,2)),            # reduce spatial size
 
    # Block 2: Detect higher-level features (shapes)
    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
 
    # Flatten feature maps into a 1-D vector
    Flatten(),
 
    # Fully-connected classifier
    Dense(128, activation='relu'),
    Dropout(0.4),                   # prevent overfitting
    Dense(10, activation='softmax') # 10 classes (digits 0-9)
])
 
model.summary()
 
# ── 5. COMPILE MODEL ─────────────────────────────────────────
# categorical_crossentropy: standard for multi-class classification
# Adam: adaptive learning-rate optimiser
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
 
# ── 6. TRAIN MODEL ───────────────────────────────────────────
# Early stopping: halt if val_accuracy stops improving
early_stop = EarlyStopping(monitor='val_accuracy',
                            patience=3,
                            restore_best_weights=True)
 
history = model.fit(
    X_train, y_train_ohe,
    epochs=15,
    batch_size=128,
    validation_split=0.1,     # 10 % of training data for validation
    callbacks=[early_stop],
    verbose=1
)
 
# ── 7. EVALUATE MODEL ────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test_ohe, verbose=0)
print(f'Test Accuracy : {test_acc*100:.2f}%')
print(f'Test Loss     : {test_loss:.4f}')
 
# ── 8. DETAILED CLASSIFICATION REPORT ───────────────────────
y_pred = np.argmax(model.predict(X_test), axis=1)
print('\nClassification Report:')
print(classification_report(y_test, y_pred,
      target_names=[str(i) for i in range(10)]))
 
# ── 9. CONFUSION MATRIX ──────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title('Confusion Matrix – MNIST Digit Classification')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()
 
# ── 10. TRAINING HISTORY PLOT ────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history['accuracy'],     label='Train')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title('Model Accuracy')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
ax1.legend()
ax2.plot(history.history['loss'],     label='Train')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title('Model Loss')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
ax2.legend()
plt.tight_layout()
plt.show()
