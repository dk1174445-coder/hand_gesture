

import cv2
import numpy as np
import tensorflow as tf

# Gesture labels (must match train_model.py)
GESTURES = ["next", "previous", "start", "stop"]

# Load trained CNN model
model = tf.keras.models.load_model(
    "models/hand_gesture_model.keras"
)

# Start webcam
cap = cv2.VideoCapture(0)

print("Hand Gesture Recognition Started")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not detected")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # Image preprocessing
    image = cv2.resize(frame, (64, 64))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    # Predict gesture
    prediction = model.predict(image, verbose=0)

    index = np.argmax(prediction)
    confidence = prediction[0][index] * 100

    gesture = GESTURES[index]

    # Display gesture and percentage
    cv2.putText(
        frame,
        f"{gesture.upper()} : {confidence:.2f}%",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
