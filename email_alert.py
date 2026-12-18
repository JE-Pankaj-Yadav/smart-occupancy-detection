"""Gmail alerts with persisted recipient, optional PDF reports, and snapshots."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import smtplib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv

LOGGER = logging.getLogger(__name__)
DEFAULT_COOLDOWN_SECONDS = 600
RETRY_SECONDS = 30


class GmailAlerter:
    def __init__(self, threshold=4, settings_file=None,
                 cooldown_seconds=DEFAULT_COOLDOWN_SECONDS):
        self.threshold = max(1, int(threshold))
        self.cooldown_seconds = max(0, int(cooldown_seconds))
        self.sender = ""
        self.app_password = ""
        self.receiver = ""
        self.env_file = Path(__file__).resolve().parent / ".env"
        self.settings_file = Path(
            settings_file or Path(__file__).resolve().parent
            / "data" / "alert_settings.json"
        )
        self._lock = threading.Lock()
        self._custom_receiver = None
        self._violation_active = False
        self._last_alert_at = None
        self._last_attempt_at = None
        self._last_error = None
        self._last_email_sent_monotonic = None
        self._last_attempt_monotonic = None
        self._email_sending = False
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="email-alert"
        )
        self.reload_credentials()
        self._load_settings()

    @staticmethod
    def _clean_env_value(value):
        value = (value or "").strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            return value[1:-1].strip()
        return value

    @staticmethod
    def is_valid_email(value):
        return bool(re.fullmatch(
            r"[^\s@]+@[^\s@]+\.[^\s@]+", (value or "").strip()
        ))

    def reload_credentials(self):
        load_dotenv(self.env_file, override=True)
        self.sender = self._clean_env_value(os.getenv("GMAIL_SENDER", ""))
        self.app_password = re.sub(
            r"\s+", "", self._clean_env_value(
                os.getenv("GMAIL_APP_PASSWORD", "")
            )
        )
        self.receiver = self._clean_env_value(os.getenv("GMAIL_RECEIVER", ""))

    def _load_settings(self):
        try:
            value = json.loads(
                self.settings_file.read_text(encoding="utf-8")
            ).get("receiver_email", "")
            value = str(value).strip()
            if value and self.is_valid_email(value):
                self._custom_receiver = value
        except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
            pass

    def get_receiver_email(self):
        self.reload_credentials()
        with self._lock:
            return self._custom_receiver or self.receiver

    def set_receiver_email(self, email):
        email = (email or "").strip().lower()
        if not self.is_valid_email(email):
            raise ValueError("Enter a valid receiver email address.")
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = self.settings_file.with_suffix(".tmp")
        temp_file.write_text(
            json.dumps({"receiver_email": email}, indent=2),
            encoding="utf-8",
        )
        temp_file.replace(self.settings_file)
        with self._lock:
            self._custom_receiver = email
        return email

    def credentials_configured(self):
        self.reload_credentials()
        receiver = self.get_receiver_email()
        values = (self.sender, self.app_password, receiver)
        placeholders = any(
            value.upper().startswith(("YOUR_", "PASTE_"))
            or "YOUR_16_CHARACTER" in value.upper()
            for value in values
        )
        return bool(self.sender and self.app_password and receiver) and not placeholders

    def set_threshold(self, threshold):
        with self._lock:
            self.threshold = max(1, int(threshold))
            self._violation_active = False
            self._last_attempt_monotonic = None

    def status(self):
        configured = self.credentials_configured()
        with self._lock:
            cooldown_remaining = 0
            if self._last_email_sent_monotonic is not None:
                cooldown_remaining = max(
                    0,
                    int(self.cooldown_seconds - (
                        time.monotonic() - self._last_email_sent_monotonic
                    )),
                )
            if not configured:
                state = "Not configured"
            elif self._email_sending:
                state = "Sending..."
            elif self._last_error:
                state = "Failed"
            elif self._last_alert_at:
                state = "Sent"
            else:
                state = "Ready"
            return {
                "violation_active": self._violation_active,
                "alert_sent": self._last_alert_at is not None,
                "last_alert_at": self._last_alert_at,
                "last_attempt_at": self._last_attempt_at,
                "email_error": self._last_error,
                "email_status": state,
                "alert_status": (
                    "Violation active" if self._violation_active
                    else "Safe / not triggered"
                ),
                "email_configured": configured,
                "email_sending": self._email_sending,
                "cooldown_seconds": self.cooldown_seconds,
                "cooldown_remaining_seconds": cooldown_remaining,
            }

    def update_count(self, count, snapshot_jpeg=None):
        """Send once per breach, retrying failures every 30 seconds."""
        with self._lock:
            if count <= self.threshold:
                self._violation_active = False
                self._last_attempt_monotonic = None
                return False

            self._violation_active = True
            if self._email_sending:
                return False

            now = time.monotonic()
            if (
                self._last_email_sent_monotonic is not None
                and now - self._last_email_sent_monotonic < self.cooldown_seconds
            ):
                return False

            if (
                self._last_attempt_monotonic is not None
                and now - self._last_attempt_monotonic < RETRY_SECONDS
            ):
                return False

            self._last_error = None
            self._email_sending = True
            self._last_attempt_monotonic = now

        try:
            self._executor.submit(self._send_alert, count, snapshot_jpeg)
            return True
        except RuntimeError as exc:
            with self._lock:
                self._email_sending = False
                self._last_error = f"Could not queue alert email: {exc}"
            LOGGER.exception("Could not queue occupancy alert email")
            return False

    def _build_message(self, count, prefix="Occupancy Alert"):
        timestamp = datetime.now().astimezone().strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        )
        subject = f"{prefix}: {count} people detected"
        body = (
            "Occupancy Alert\n\n"
            f"Detected people: {count}\n"
            f"Allowed maximum: {self.threshold}\n"
            "Status: OCCUPANCY LIMIT EXCEEDED\n"
            f"Timestamp: {timestamp}\n"
        )
        return subject, body, timestamp

    def _create_pdf_report(self, count, timestamp, snapshot):
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        )

        output = io.BytesIO()
        styles = getSampleStyleSheet()
        story = [
            Paragraph(
                "Smart Occupancy Detection - Incident Report",
                styles["Title"],
            ),
            Spacer(1, 14),
        ]
        table = Table(
            [
                ["Event timestamp", timestamp],
                ["Alert detail", "Occupancy limit exceeded"],
                ["Detected occupancy", str(count)],
                ["Maximum allowed", str(self.threshold)],
                ["Status", "ACTION REQUIRED"],
            ],
            colWidths=[1.7 * inch, 4.4 * inch],
        )
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF8")),
            ("TEXTCOLOR", (0, 4), (-1, 4), colors.HexColor("#B42318")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#C7D2E5")),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        story.extend([table, Spacer(1, 16)])

        if snapshot:
            try:
                image = Image(io.BytesIO(snapshot))
                image._restrictSize(6.0 * inch, 4.2 * inch)
                story.extend([
                    Paragraph("Captured camera snapshot", styles["Heading2"]),
                    Spacer(1, 8),
                    image,
                ])
            except Exception:
                LOGGER.exception("Snapshot could not be embedded in PDF report")
                story.append(Paragraph(
                    "Snapshot could not be embedded.", styles["BodyText"]
                ))
        else:
            story.append(Paragraph(
                "No camera snapshot was available at the alert time.",
                styles["BodyText"],
            ))

        SimpleDocTemplate(
            output, pagesize=A4,
            leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        ).build(story)
        return output.getvalue()

    def _send_via_gmail(self, message):
        try:
            with smtplib.SMTP_SSL(
                "smtp.gmail.com", 465, timeout=25
            ) as smtp:
                smtp.login(self.sender, self.app_password)
                smtp.send_message(message)
                return
        except Exception as ssl_error:
            LOGGER.warning(
                "Gmail SSL/465 attempt failed; trying STARTTLS/587: %s",
                ssl_error,
            )
            try:
                with smtplib.SMTP(
                    "smtp.gmail.com", 587, timeout=25
                ) as smtp:
                    smtp.ehlo()
                    smtp.starttls()
                    smtp.ehlo()
                    smtp.login(self.sender, self.app_password)
                    smtp.send_message(message)
                    return
            except Exception as starttls_error:
                raise RuntimeError(
                    "Gmail SMTP failed on SSL/465 and STARTTLS/587. "
                    f"SSL error: {ssl_error}; "
                    f"STARTTLS error: {starttls_error}"
                ) from starttls_error

    def _send_alert(self, count, snapshot_jpeg=None):
        subject, body, timestamp = self._build_message(count)
        with self._lock:
            self._last_attempt_at = timestamp

        try:
            if not self.credentials_configured():
                raise RuntimeError(
                    "Gmail is not configured. Set GMAIL_SENDER, "
                    "GMAIL_APP_PASSWORD and GMAIL_RECEIVER in .env."
                )

            message = EmailMessage()
            message["From"] = self.sender
            message["To"] = self.get_receiver_email()
            message["Subject"] = subject
            message.set_content(body)

            # Attachments are optional: an attachment-generation problem must
            # never prevent the main occupancy alert from being emailed.
            try:
                pdf_report = self._create_pdf_report(
                    count, timestamp, snapshot_jpeg
                )
                message.add_attachment(
                    pdf_report,
                    maintype="application",
                    subtype="pdf",
                    filename="occupancy_alert_report.pdf",
                )
            except Exception:
                LOGGER.exception(
                    "Could not create/attach PDF report; sending email "
                    "without the PDF attachment."
                )

            if snapshot_jpeg:
                try:
                    message.add_attachment(
                        snapshot_jpeg,
                        maintype="image",
                        subtype="jpeg",
                        filename="occupancy_snapshot.jpg",
                    )
                except Exception:
                    LOGGER.exception(
                        "Could not attach camera snapshot; continuing "
                        "without the snapshot attachment."
                    )

            self._send_via_gmail(message)

            with self._lock:
                self._last_alert_at = timestamp
                self._last_email_sent_monotonic = time.monotonic()
                self._last_error = None
                self._email_sending = False
            LOGGER.info(
                "Occupancy alert email successfully sent to %s (%s people).",
                message["To"], count,
            )
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
                self._email_sending = False
            LOGGER.exception("Automatic occupancy alert email failed")

    def send_test_email(self):
        if not self.credentials_configured():
            return {
                "ok": False,
                "message": (
                    "Gmail is not configured. Set sender, app password, "
                    "and receiver email in .env."
                ),
            }

        subject, body, timestamp = self._build_message(
            0, "Smart Occupancy Test"
        )
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = self.get_receiver_email()
        message["Subject"] = subject
        message.set_content(
            body + "\nThis is a manual SMTP connectivity test."
        )

        try:
            self._send_via_gmail(message)
            return {
                "ok": True,
                "message": f"Test email sent to {self.get_receiver_email()}.",
                "timestamp": timestamp,
            }
        except Exception as exc:
            LOGGER.exception("Test email failed")
            return {
                "ok": False,
                "message": f"Test email failed: {exc}",
                "timestamp": timestamp,
            }

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
