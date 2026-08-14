#!/usr/bin/env python3
"""Prithvi AI Litter Detection System — startup script."""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_dependencies() -> list[str]:
    missing = []
    for pkg, import_name in [
        ("opencv-python", "cv2"),
        ("numpy", "numpy"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("python-dotenv", "dotenv"),
        ("ultralytics", "ultralytics"),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)
    return missing


def print_banner(settings, demo_mode: bool) -> None:
    model_name = Path(settings.model_path).name
    camera = "Demo Video" if demo_mode else "USB Webcam"
    zone = settings.zone_name

    print()
    print("Prithvi AI Litter Detection System")
    print("-----------------------------------")
    print()
    print(f"AI Model: {model_name}")
    print(f"Camera: {camera}")
    print(f"Zone: {zone}")
    print("Database: SQLite")
    print()
    print("Dashboard:")
    print(f"http://{settings.host}:{settings.port}")
    print()
    if demo_mode:
        print("Mode: DEMO (using sample video)")
    print("System ready.")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Prithvi AI Litter Detection System")
    parser.add_argument("--demo", action="store_true", help="Use demo video instead of webcam")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--host", default=None, help="Override host")
    parser.add_argument("--port", type=int, default=None, help="Override port")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    missing = check_dependencies()
    if missing:
        print("Missing dependencies:", ", ".join(missing))
        print("Install with: pip install -r requirements.txt")
        return 1

    from app.config import ensure_directories, load_settings
    from app.database.database import init_database

    settings = load_settings()
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    settings.demo_mode = args.demo

    ensure_directories()
    init_database()

    print_banner(settings, args.demo)

    import uvicorn
    from app.main import create_app

    app = create_app(settings, demo_mode=args.demo)
    url = f"http://{settings.host}:{settings.port}"

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    except KeyboardInterrupt:
        print("\nShutting down...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
