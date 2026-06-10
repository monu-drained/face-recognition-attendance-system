"""
attendance_system.py
Core module that handles real-time face detection and attendance recording.
"""

import cv2
import os
import csv
import pickle
import numpy as np
from datetime import datetime
from utils.face_utils import preprocess_frame, draw_bounding_box
from utils.logger import get_logger

logger = get_logger(__name__)


class AttendanceSystem:
    """
    Real-time face recognition attendance system using OpenCV.
    """

    def __init__(self, camera_index=0, confidence_threshold=0.6, output_dir="data/attendance"):
        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.output_dir = output_dir
        self.attendance_log = {}          # {name: first_seen_timestamp}
        self.known_faces = []             # List of (name, encoding)
        self.face_cascade = None
        self.recognizer = None

        os.makedirs(self.output_dir, exist_ok=True)
        self._load_models()
        self._load_known_faces()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _load_models(self):
        """Load Haar-cascade detector and LBPH recogniser."""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load cascade classifier from {cascade_path}")

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        model_path = "models/trained_model.yml"
        labels_path = "models/labels.pkl"

        if os.path.exists(model_path) and os.path.exists(labels_path):
            self.recognizer.read(model_path)
            with open(labels_path, "rb") as f:
                self.label_map = pickle.load(f)   # {int_label: name}
            logger.info("Loaded trained model from %s", model_path)
        else:
            logger.warning(
                "No trained model found at %s. "
                "Run 'python main.py register' to add faces first.",
                model_path,
            )
            self.label_map = {}

    def _load_known_faces(self):
        """Load metadata for known faces from the data directory."""
        known_faces_dir = "data/known_faces"
        if not os.path.exists(known_faces_dir):
            return
        for name in os.listdir(known_faces_dir):
            person_dir = os.path.join(known_faces_dir, name)
            if os.path.isdir(person_dir):
                self.known_faces.append(name)
        logger.info("Known identities loaded: %s", self.known_faces)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        """Start the webcam loop for real-time attendance tracking."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera at index {self.camera_index}")

        logger.info("Camera started. Press 'q' to quit.")
        print("\n[INFO] System running — press 'q' to quit.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame from camera.")
                break

            processed = preprocess_frame(frame)
            faces = self._detect_faces(processed)

            for (x, y, w, h) in faces:
                face_roi = processed[y : y + h, x : x + w]
                name, confidence = self._recognise(face_roi)

                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                label = f"{name} ({confidence:.0f}%)" if name != "Unknown" else "Unknown"
                draw_bounding_box(frame, x, y, w, h, label, color)

                if name != "Unknown":
                    self._record_attendance(name)

            # Overlay stats
            self._draw_overlay(frame)
            cv2.imshow("Face Recognition Attendance System", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        self._save_attendance()
        logger.info("Session ended. Attendance saved.")

    # ------------------------------------------------------------------
    # Detection & recognition
    # ------------------------------------------------------------------

    def _detect_faces(self, gray_frame):
        """Return list of (x, y, w, h) bounding boxes."""
        return self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

    def _recognise(self, face_roi):
        """Return (name, confidence_pct). Lower LBPH distance = better match."""
        if not self.label_map:
            return "Unknown", 0.0

        try:
            face_resized = cv2.resize(face_roi, (200, 200))
            label_id, distance = self.recognizer.predict(face_resized)
            # Convert LBPH distance to a 0-100 confidence score
            confidence = max(0.0, 100.0 - distance)
            if confidence / 100.0 >= self.confidence_threshold:
                name = self.label_map.get(label_id, "Unknown")
                return name, confidence
        except Exception as exc:
            logger.debug("Recognition error: %s", exc)

        return "Unknown", 0.0

    # ------------------------------------------------------------------
    # Attendance management
    # ------------------------------------------------------------------

    def _record_attendance(self, name):
        """Mark a person as present (first detection only)."""
        if name not in self.attendance_log:
            timestamp = datetime.now()
            self.attendance_log[name] = timestamp
            logger.info("Marked present: %s at %s", name, timestamp.strftime("%H:%M:%S"))
            print(f"  ✓  {name} marked present at {timestamp.strftime('%H:%M:%S')}")

    def _save_attendance(self):
        """Persist attendance log to a dated CSV file."""
        date_str = datetime.now().strftime("%Y-%m-%d")
        filename = os.path.join(self.output_dir, f"attendance_{date_str}.csv")

        with open(filename, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Name", "Date", "Time", "Status"])
            for name, ts in sorted(self.attendance_log.items(), key=lambda x: x[1]):
                writer.writerow([name, ts.strftime("%Y-%m-%d"), ts.strftime("%H:%M:%S"), "Present"])

        print(f"\n[INFO] Attendance saved → {filename}")
        logger.info("Attendance CSV written to %s", filename)

    # ------------------------------------------------------------------
    # UI overlay
    # ------------------------------------------------------------------

    def _draw_overlay(self, frame):
        present_count = len(self.attendance_log)
        time_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(frame, time_str, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"Present: {present_count}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
