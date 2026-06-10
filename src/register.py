"""
register.py
Captures face samples from a webcam and trains / updates the LBPH recogniser.
"""

import cv2
import os
import pickle
import numpy as np
from utils.face_utils import preprocess_frame
from utils.logger import get_logger

logger = get_logger(__name__)


def register_face(name: str, camera_index: int = 0, num_samples: int = 30):
    """
    Capture face samples for `name` and retrain the LBPH recogniser.

    Parameters
    ----------
    name         : Display name / identity label.
    camera_index : OpenCV VideoCapture index.
    num_samples  : How many valid face crops to capture.
    """
    save_dir = os.path.join("data", "known_faces", name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {camera_index}")

    print(f"\n[INFO] Registering '{name}'. Look at the camera.")
    print("[INFO] Press 'q' to cancel.\n")

    count = 0
    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break

        gray = preprocess_frame(frame)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            face_roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
            img_path = os.path.join(save_dir, f"{count:04d}.jpg")
            cv2.imwrite(img_path, face_roi)
            count += 1

            # Visual feedback
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Capturing {count}/{num_samples}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Register Face — press 'q' to cancel", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Registration cancelled.")
            cap.release()
            cv2.destroyAllWindows()
            return

    cap.release()
    cv2.destroyAllWindows()

    if count < num_samples:
        print(f"[WARNING] Only captured {count} samples (needed {num_samples}).")
    else:
        print(f"[INFO] Captured {count} samples for '{name}'.")

    _train_model()


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def _train_model():
    """Scan all registered faces and (re)train the LBPH recogniser."""
    print("[INFO] Training model …")
    known_faces_dir = os.path.join("data", "known_faces")
    faces, labels, label_map = [], [], {}
    current_label = 0

    for person_name in sorted(os.listdir(known_faces_dir)):
        person_dir = os.path.join(known_faces_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        label_map[current_label] = person_name
        for img_file in os.listdir(person_dir):
            if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(current_label)

        current_label += 1

    if not faces:
        print("[ERROR] No face images found. Nothing to train.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save("models/trained_model.yml")

    with open("models/labels.pkl", "wb") as f:
        pickle.dump(label_map, f)

    print(f"[INFO] Model trained with {len(faces)} images across {len(label_map)} identities.")
    print(f"[INFO] Identities: {list(label_map.values())}")
    logger.info("Model saved to models/trained_model.yml with label_map: %s", label_map)
