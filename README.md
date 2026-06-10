# 🎓 Face Recognition Attendance System

An automated attendance management system built with **Python** and **OpenCV** that identifies individuals through facial recognition and records attendance in real time — eliminating manual tracking entirely.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Real-time detection** | Haar-cascade face detector running on live webcam feed |
| **LBPH recognition** | Local Binary Patterns Histograms — lightweight, works offline |
| **Image preprocessing** | Grayscale conversion → histogram equalisation → Gaussian blur |
| **Automated logging** | Attendance written to a timestamped CSV per session |
| **HTML reports** | One-command generation of styled HTML summary pages |
| **Multi-person support** | Register as many identities as needed; model retrains incrementally |
| **Configurable threshold** | Tune recognition confidence via CLI flag |

---

## 📁 Project Structure

```
face_recognition_attendance/
├── main.py                     # CLI entry point
├── requirements.txt
├── .gitignore
├── README.md
│
├── src/
│   ├── attendance_system.py    # Core real-time recognition loop
│   ├── register.py             # Face registration & model training
│   └── report_generator.py     # CSV / HTML report generation
│
├── utils/
│   ├── face_utils.py           # Preprocessing & drawing helpers
│   └── logger.py               # Centralised logging
│
├── tests/
│   ├── test_face_utils.py
│   └── test_attendance.py
│
├── data/
│   ├── known_faces/            # Captured face samples per person
│   └── attendance/             # Generated attendance CSVs & reports
│
├── models/                     # Trained LBPH model + label map
│   ├── trained_model.yml       # (generated after training)
│   └── labels.pkl              # (generated after training)
│
└── logs/
    └── system.log
```

---

## 🚀 Quick Start

### 1 — Clone & install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/face-recognition-attendance.git
cd face-recognition-attendance

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Note:** `opencv-contrib-python` is required for the LBPH face recogniser.
> Do **not** install both `opencv-python` and `opencv-contrib-python` — they conflict.

### 2 — Register faces

```bash
python main.py register --name "Alice"
```

The system opens your webcam and captures **30 face samples** automatically.
Repeat for every person you want to track.

```bash
python main.py register --name "Bob" --samples 40
```

### 3 — Start the attendance system

```bash
python main.py start
```

Press **`q`** to stop the session. Attendance is saved to `data/attendance/attendance_YYYY-MM-DD.csv`.

### 4 — Generate a report

```bash
# Print summary to console (CSV)
python main.py report --date 2024-06-01

# Generate an HTML page
python main.py report --date 2024-06-01 --format html
```

---

## ⚙️ CLI Reference

```
python main.py <command> [options]

Commands:
  start      Start real-time attendance tracking
  register   Register a new person
  report     Generate an attendance report

start options:
  --camera      INT    Camera index (default: 0)
  --confidence  FLOAT  Recognition confidence threshold 0-1 (default: 0.6)
  --output      PATH   Output directory for CSVs (default: data/attendance)

register options:
  --name        STR    Person's display name  [required]
  --camera      INT    Camera index (default: 0)
  --samples     INT    Face samples to capture (default: 30)

report options:
  --date        STR    Target date YYYY-MM-DD (default: today)
  --format      STR    csv | html (default: csv)
```

---

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

---

## 🔧 How It Works

```
Webcam frame
    │
    ▼
preprocess_frame()          ← grayscale → equaliseHist → GaussianBlur
    │
    ▼
Haar Cascade detectMultiScale()   ← locate face bounding boxes
    │
    ▼
LBPH recognizer.predict()         ← match against trained model
    │
    ▼
Confidence ≥ threshold?
  YES → record_attendance()  → CSV log
  NO  → label as "Unknown"
```

### Preprocessing pipeline

1. **Grayscale conversion** — reduces dimensionality; most face features are luminance-based.
2. **Histogram equalisation** — compensates for poor/uneven lighting.
3. **Gaussian blur** — suppresses camera noise before detection.

### Recognition algorithm

The **LBPH** (Local Binary Patterns Histograms) algorithm encodes texture around each pixel using a binary comparison with neighbours, producing a compact histogram descriptor. It is rotation- and lighting-tolerant and trains in seconds on a CPU.

---

## 📊 Sample Attendance CSV

```
Name,Date,Time,Status
Alice,2024-06-01,09:03:22,Present
Bob,2024-06-01,09:07:45,Present
Charlie,2024-06-01,09:15:10,Present
```

---

## 🛠 Requirements

- Python 3.8+
- Webcam (built-in or USB)
- opencv-contrib-python ≥ 4.8
- numpy ≥ 1.24

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push and open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
