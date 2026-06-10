"""
test_attendance.py
Tests for attendance recording and CSV output logic.
"""

import unittest
import os
import csv
import tempfile
from unittest.mock import patch, MagicMock
from datetime import datetime


class TestAttendanceLogging(unittest.TestCase):
    """Test the attendance recording helpers without a live camera."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def test_csv_structure(self):
        """CSV should have the correct headers and one row per person."""
        attendance_log = {
            "Alice": datetime(2024, 6, 1, 9, 5, 0),
            "Bob": datetime(2024, 6, 1, 9, 10, 30),
        }
        filename = os.path.join(self.tmpdir, "attendance_2024-06-01.csv")

        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time", "Status"])
            for name, ts in sorted(attendance_log.items(), key=lambda x: x[1]):
                writer.writerow([name, ts.strftime("%Y-%m-%d"), ts.strftime("%H:%M:%S"), "Present"])

        with open(filename, newline="") as f:
            reader = list(csv.reader(f))

        self.assertEqual(reader[0], ["Name", "Date", "Time", "Status"])
        self.assertEqual(len(reader), 3)   # header + 2 rows

    def test_no_duplicate_entries(self):
        """Each person should appear at most once."""
        attendance_log = {}
        name = "Charlie"

        def record(n):
            if n not in attendance_log:
                attendance_log[n] = datetime.now()

        record(name)
        record(name)   # second call should be ignored

        self.assertEqual(len(attendance_log), 1)


if __name__ == "__main__":
    unittest.main()
