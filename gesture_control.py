
import cv2
import numpy as np
import tensorflow as tf
import pyautogui
import time

# Load trained model
model = tf.keras.models.load_model(
    "models/hand_gesture_model.keras"
)

# Gesture order from train_model.py
GESTURES = ["next", "previous", "start", "stop"]

# Open webcam
cap = cv2.VideoCapture(0)

last_action = ""
last_action_time = 0

print("Gesture Control Started")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Preprocessing
    image = cv2.resize(frame, (64, 64))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    # Prediction
    prediction = model.predict(image, verbose=0)

    index = np.argmax(prediction)
    confidence = prediction[0][index] * 100

    gesture = GESTURES[index]

    current_time = time.time()

    # Only act when confidence is above 85%
    if confidence >= 85 and current_time - last_action_time > 2:

        if gesture == "next":
            pyautogui.press("right")
            last_action = "NEXT SLIDE"

        elif gesture == "previous":
            pyautogui.press("left")
            last_action = "PREVIOUS SLIDE"

        elif gesture == "start":
            pyautogui.press("f5")
            last_action = "START PRESENTATION"

        elif gesture == "stop":
            pyautogui.press("esc")
            last_action = "STOP PRESENTATION"

        last_action_time = current_time

    # Display prediction
    cv2.putText(
        frame,
        f"{gesture.upper()} : {confidence:.1f}%",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Action: {last_action}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.imshow("Gesture Computer Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
