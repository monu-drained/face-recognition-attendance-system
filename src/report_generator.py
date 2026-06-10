"""
report_generator.py
Reads attendance CSV files and produces summary reports.
"""

import os
import csv
from datetime import date, datetime
from utils.logger import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    def __init__(self, attendance_dir="data/attendance"):
        self.attendance_dir = attendance_dir

    def generate(self, date: str = None, fmt: str = "csv"):
        target_date = date or datetime.now().strftime("%Y-%m-%d")
        filename = os.path.join(self.attendance_dir, f"attendance_{target_date}.csv")

        if not os.path.exists(filename):
            print(f"[ERROR] No attendance file found for {target_date}: {filename}")
            return

        records = self._read_csv(filename)

        if fmt == "html":
            self._generate_html(records, target_date)
        else:
            self._print_csv_summary(records, target_date)

    def _read_csv(self, path):
        records = []
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(row)
        return records

    def _print_csv_summary(self, records, target_date):
        print(f"\n{'='*50}")
        print(f"  Attendance Report — {target_date}")
        print(f"{'='*50}")
        print(f"{'Name':<25} {'Time':<12} {'Status'}")
        print("-" * 50)
        for r in records:
            print(f"{r['Name']:<25} {r['Time']:<12} {r['Status']}")
        print("-" * 50)
        print(f"  Total Present: {len(records)}")
        print(f"{'='*50}\n")

    def _generate_html(self, records, target_date):
        rows_html = "\n".join(
            f"<tr><td>{r['Name']}</td><td>{r['Date']}</td>"
            f"<td>{r['Time']}</td><td>{r['Status']}</td></tr>"
            for r in records
        )
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Attendance Report — {target_date}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; }}
    h1   {{ color: #333; }}
    table {{ border-collapse: collapse; width: 60%; }}
    th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
    th   {{ background: #4CAF50; color: white; }}
    tr:nth-child(even) {{ background: #f2f2f2; }}
  </style>
</head>
<body>
  <h1>Attendance Report</h1>
  <p><strong>Date:</strong> {target_date} &nbsp;|&nbsp;
     <strong>Total Present:</strong> {len(records)}</p>
  <table>
    <thead>
      <tr><th>Name</th><th>Date</th><th>Time</th><th>Status</th></tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
</body>
</html>"""
        out_path = os.path.join(self.attendance_dir, f"report_{target_date}.html")
        with open(out_path, "w") as f:
            f.write(html)
        print(f"[INFO] HTML report saved → {out_path}")
