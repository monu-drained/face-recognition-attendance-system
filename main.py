"""
Face Recognition Attendance System
====================================
Main entry point for the attendance system.
Run this file to start the system.
"""

import argparse
import sys
from src.attendance_system import AttendanceSystem
from src.register import register_face


def parse_args():
    parser = argparse.ArgumentParser(description="Face Recognition Attendance System")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Start attendance tracking
    start_parser = subparsers.add_parser("start", help="Start the attendance system")
    start_parser.add_argument(
        "--camera", type=int, default=0, help="Camera index (default: 0)"
    )
    start_parser.add_argument(
        "--confidence", type=float, default=0.6, help="Recognition confidence threshold (default: 0.6)"
    )
    start_parser.add_argument(
        "--output", type=str, default="data/attendance", help="Attendance output directory"
    )

    # Register a new face
    register_parser = subparsers.add_parser("register", help="Register a new person")
    register_parser.add_argument("--name", type=str, required=True, help="Name of the person")
    register_parser.add_argument(
        "--camera", type=int, default=0, help="Camera index (default: 0)"
    )
    register_parser.add_argument(
        "--samples", type=int, default=30, help="Number of face samples to capture (default: 30)"
    )

    # Generate report
    report_parser = subparsers.add_parser("report", help="Generate attendance report")
    report_parser.add_argument("--date", type=str, default=None, help="Date (YYYY-MM-DD). Defaults to today.")
    report_parser.add_argument("--format", type=str, choices=["csv", "html"], default="csv")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.command == "start":
        print("[INFO] Starting Face Recognition Attendance System...")
        system = AttendanceSystem(
            camera_index=args.camera,
            confidence_threshold=args.confidence,
            output_dir=args.output,
        )
        system.run()

    elif args.command == "register":
        print(f"[INFO] Registering new face for: {args.name}")
        register_face(name=args.name, camera_index=args.camera, num_samples=args.samples)

    elif args.command == "report":
        from src.report_generator import ReportGenerator
        generator = ReportGenerator(attendance_dir="data/attendance")
        generator.generate(date=args.date, fmt=args.format)

    else:
        print("No command specified. Use --help for usage information.")
        sys.exit(1)


if __name__ == "__main__":
    main()
