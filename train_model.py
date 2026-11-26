
import os
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

# Dataset configuration
DATASET_PATH = "dataset"
MODEL_PATH = "models/hand_gesture_model.keras"

GESTURES = ["next", "previous", "start", "stop"]
IMG_SIZE = 64

images = []
labels = []

print("Loading hand gesture dataset...")

# Load images from each gesture folder
for label, gesture in enumerate(GESTURES):

    folder = os.path.join(DATASET_PATH, gesture)

    for filename in os.listdir(folder):

        image_path = os.path.join(folder, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        images.append(image)
        labels.append(label)

    print(f"{gesture}: images loaded")

# Convert data into NumPy arrays
X = np.array(images, dtype=np.float32) / 255.0
y = np.array(labels)

print("Total images:", len(X))

# Convert labels into categorical format
y = to_categorical(y, num_classes=len(GESTURES))

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

# Build CNN model
model = models.Sequential([

    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(len(GESTURES), activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train model
print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=16,
    validation_split=0.2
)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# Save trained model
os.makedirs("models", exist_ok=True)

model.save(MODEL_PATH)

print("\nModel successfully saved!")
print("Location:", MODEL_PATH)
