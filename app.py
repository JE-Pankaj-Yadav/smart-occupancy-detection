"""Flask web application for the Smart Occupancy Detection and Alert System."""
from __future__ import annotations

import atexit
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request

from detector import OccupancyDetector, VideoProcessor
from email_alert import GmailAlerter

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

DEFAULT_MAX_PEOPLE = int(os.getenv("MAX_PEOPLE", "4"))
DEFAULT_CONFIDENCE = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))
DEFAULT_VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "0")
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.pt")
EMAIL_COOLDOWN_SECONDS = int(os.getenv("EMAIL_COOLDOWN_SECONDS", "600"))

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

detector = OccupancyDetector(MODEL_PATH, DEFAULT_CONFIDENCE)
alerter = GmailAlerter(
    DEFAULT_MAX_PEOPLE,
    cooldown_seconds=EMAIL_COOLDOWN_SECONDS,
)
processor = VideoProcessor(
    detector,
    DEFAULT_VIDEO_SOURCE,
    on_count=alerter.update_count,
    threshold=DEFAULT_MAX_PEOPLE,
)


def generate_frames():
    sequence = -1
    while True:
        jpeg, sequence = processor.wait_for_frame(sequence, timeout=1.0)
        if jpeg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n" + jpeg + b"\r\n"
            )
        else:
            # Avoid a busy loop while the processor is stopped or opening a camera.
            time.sleep(0.1)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/video_feed")
def video_feed():
    response = Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    return response


@app.get("/api/status")
def api_status():
    snapshot = processor.get_snapshot()
    _, count, error, last_frame_time, confidence = snapshot
    alert = alerter.status()
    threshold = alerter.threshold

    return jsonify(
        {
            "occupancy": count,
            "threshold": threshold,
            "safe": count <= threshold,
            "status": (
                "SAFE"
                if count <= threshold
                else "OCCUPANCY LIMIT EXCEEDED"
            ),
            "processing": processor.running,
            "error": error,
            "last_frame_time": last_frame_time,
            "confidence": confidence,
            "source": processor.source,
            "model": MODEL_PATH,
            **detector.runtime_info(),
            **alert,
        }
    )


@app.post("/api/config")
def configure():
    data = request.get_json(silent=True) or {}

    source = str(data.get("source", processor.source)).strip()
    if not source:
        return jsonify({"ok": False, "error": "Webcam IP, stream URL, or video source is required."}), 400

    try:
        max_people = int(data.get("max_people", alerter.threshold))
        if max_people < 1 or max_people > 10000:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Maximum allowed people must be a whole number from 1 to 10000."}), 400

    try:
        confidence = float(data.get("confidence", detector.confidence))
        if not 0.01 <= confidence <= 1.0:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Confidence must be between 0.01 and 1.00."}), 400

    was_running = processor.running
    processor.stop()
    processor.set_source(source)
    detector.set_confidence(confidence)
    alerter.set_threshold(max_people)
    processor.set_threshold(max_people)

    if was_running:
        processor.start()

    return jsonify(
        {
            "ok": True,
            "source": processor.source,
            "max_people": alerter.threshold,
            "confidence_threshold": detector.confidence,
        }
    )


@app.get("/api/settings/email")
def get_receiver_email():
    """Return the custom recipient when set, otherwise the .env default."""
    return jsonify({"email": alerter.get_receiver_email()})


@app.post("/api/settings/email")
def update_receiver_email():
    data = request.get_json(silent=True) or {}
    try:
        email = alerter.set_receiver_email(data.get("email", ""))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        app.logger.exception("Could not persist receiver email")
        return jsonify({"ok": False, "error": f"Could not save receiver email: {exc}"}), 500
    return jsonify({"ok": True, "email": email, "message": "Receiver email updated successfully."})


@app.post("/api/start")
def start():
    processor.start()
    return jsonify({"ok": True})


@app.post("/api/stop")
def stop():
    processor.stop()
    return jsonify({"ok": True})


@app.post("/api/test-email")
def test_email():
    result = alerter.send_test_email()
    return jsonify(result), (200 if result["ok"] else 400)


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "smart-occupancy-detection"})


def shutdown():
    processor.stop()
    alerter.shutdown()


atexit.register(shutdown)


if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_HOST", "0.0.0.0"),
        port=int(os.getenv("FLASK_PORT", "5000")),
        debug=False,
    )
