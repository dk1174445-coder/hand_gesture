
import cv2
import os

# Project dataset location
DATASET_PATH = "dataset"

# Gesture names
GESTURES = ["stop", "start", "next", "previous"]

# Number of images to collect for each gesture
IMAGES_PER_GESTURE = 100

# Create dataset folders automatically
for gesture in GESTURES:
    os.makedirs(os.path.join(DATASET_PATH, gesture), exist_ok=True)


def collect_images(gesture):
    folder = os.path.join(DATASET_PATH, gesture)

    # Count existing images so we don't overwrite them
    existing = len([
        name for name in os.listdir(folder)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Webcam could not be opened.")
        return

    print(f"\nCollecting images for: {gesture.upper()}")
    print("Place your hand inside the rectangle.")
    print("Press SPACE to capture an image.")
    print("Press Q to quit.")

    while existing < IMAGES_PER_GESTURE:
        success, frame = camera.read()

        if not success:
            print("Could not read from webcam.")
            break

        # Mirror the webcam image
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Create a square region in the centre
        box_size = min(300, height - 20, width - 20)
        x1 = (width - box_size) // 2
        y1 = (height - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Gesture: {gesture.upper()}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {existing}/{IMAGES_PER_GESTURE}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("Hand Gesture Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE key
            hand_image = frame[y1:y2, x1:x2]

            filename = os.path.join(
                folder,
                f"{gesture}_{existing + 1:04d}.jpg"
            )

            cv2.imwrite(filename, hand_image)
            existing += 1

            print(f"Saved {existing}/{IMAGES_PER_GESTURE}")

        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    print(f"Finished collecting {existing} images for {gesture}.")


# Main program
print("HAND GESTURE IMAGE COLLECTION")
print("--------------------------------")

print("Available gestures:")
for gesture in GESTURES:
    print("-", gesture)

selected_gesture = input(
    "\nEnter gesture name (stop/start/next/previous): "
).strip().lower()

if selected_gesture in GESTURES:
    collect_images(selected_gesture)
else:
    print("Invalid gesture name. Please try again.")
