"""Send an email through Gmail SMTP, or through AWS SES when no app password is set.

:func:`send_email` never raises: a failed notification must not stop the caller.
SES delivers reliably only for a verified sender domain; it can drop mail from an
``@gmail.com`` sender without an error.
"""

from __future__ import annotations

import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Final, Mapping, Protocol, cast

from krepis import _dedup
from krepis.logging import redact_secrets
from krepis.secrets import get_secret

logger = logging.getLogger(__name__)

GMAIL_SMTP_HOST: Final[str] = "smtp.gmail.com"
GMAIL_SMTP_PORT: Final[int] = 587
SMTP_TIMEOUT_SEC: Final[int] = 30
DEFAULT_AWS_REGION: Final[str] = "us-east-1"

# Separate from the alert markers, so that the two never collide in one bucket.
EMAIL_DEDUP_MARKER_PREFIX: Final[str] = "_email/_dedup"
DEFAULT_EMAIL_DEDUP_BUCKET: Final[str] = _dedup.DEFAULT_DEDUP_BUCKET
DEFAULT_EMAIL_DEDUP_WINDOW_MIN: Final[int] = 1440  # 24h — one send per calendar day by default


class _SESClient(Protocol):
    """The one method this module calls on the untyped SES client."""

    def send_email(
        self,
        *,
        Source: str,
        Destination: Mapping[str, list[str]],
        Message: Mapping[str, object],
    ) -> object: ...


def _resolve_recipients(recipients: list[str] | None) -> list[str]:
    """Return ``recipients``, or the comma-separated ``EMAIL_RECIPIENTS`` secret."""
    if recipients:
        return [r.strip() for r in recipients if r and r.strip()]
    raw = get_secret("EMAIL_RECIPIENTS", required=False, default="") or ""
    return [r.strip() for r in raw.split(",") if r.strip()]


def _send_via_gmail(
    *, sender: str, recipients: list[str], subject: str,
    plain_body: str, html: str | None, app_password: str,
) -> bool:
    """Send through Gmail SMTP with STARTTLS. Returns True on success."""
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    if html:
        msg.attach(MIMEText(html, "html", "utf-8"))
    try:
        with smtplib.SMTP(
            GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, timeout=SMTP_TIMEOUT_SEC
        ) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(sender, app_password)
            server.sendmail(sender, recipients, msg.as_string())
        logger.info("Email sent via Gmail SMTP: %r -> %d recipient(s)", subject, len(recipients))
        return True
    except smtplib.SMTPAuthenticationError as e:
        logger.error(
            "Gmail SMTP auth failed: %s. Check GMAIL_APP_PASSWORD and 2FA.", e
        )
        return False
    except Exception as e:
        logger.error("Gmail SMTP send error: %s", e)
        return False


def _send_via_ses(
    *, sender: str, recipients: list[str], subject: str,
    plain_body: str, html: str | None, region: str,
) -> bool:
    """Send through AWS SES. Returns True on success."""
    logger.warning(
        "GMAIL_APP_PASSWORD not set — falling back to SES. "
        "If sender is @gmail.com, email may be silently dropped."
    )
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # no boto3 stubs in the base install
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # ditto
    except Exception as e:
        logger.error("SES email error: %s", e)
        return False

    try:
        ses = cast("_SESClient", boto3.client("ses", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # untyped SDK
        body_part: dict[str, dict[str, str]] = {
            "Text": {"Data": plain_body, "Charset": "UTF-8"},
        }
        if html:
            body_part["Html"] = {"Data": html, "Charset": "UTF-8"}
        message: dict[str, object] = {
            "Subject": {"Data": subject, "Charset": "UTF-8"},
            "Body": body_part,
        }
        ses.send_email(
            Source=sender,
            Destination={"ToAddresses": recipients},
            Message=message,
        )
        logger.info("Email sent via SES: %r -> %d recipient(s)", subject, len(recipients))
        return True
    except ClientError as e:
        response = cast("Mapping[str, Mapping[str, str]]", e.response)
        logger.error("SES send failed: %s", response["Error"]["Message"])
        return False
    except Exception as e:
        logger.error("SES email error: %s", e)
        return False


def send_email(
    subject: str,
    body: str,
    *,
    recipients: list[str] | None = None,
    html: str | None = None,
    sender: str | None = None,
    region: str | None = None,
    dedup_key: str | None = None,
    dedup_window_min: int | None = DEFAULT_EMAIL_DEDUP_WINDOW_MIN,
    dedup_bucket: str | None = None,
) -> bool:
    """Send one email. Returns True if it was sent or was a duplicate, else False.

    Never raises; a failure or missing configuration is logged. Secret-shaped
    text in the subject and body is redacted.

    With ``dedup_key`` the email is sent at most once per window. Use a key for the
    unit of work, such as ``f"backtest-digest:{trading_day}"``. When the marker
    cannot be read the email is sent, because a duplicate is better than a loss.

    :param subject: Subject line.
    :param body: Plain-text body.
    :param recipients: Replaces the ``EMAIL_RECIPIENTS`` secret.
    :param html: Optional HTML body, sent beside the plain text.
    :param sender: Replaces the ``EMAIL_SENDER`` secret.
    :param region: AWS region for SES; replaces ``AWS_REGION``.
    :param dedup_key: Same key and window: one email. ``None`` sends always.
    :param dedup_window_min: Window in minutes; ``None`` means forever.
    :param dedup_bucket: S3 bucket of the markers.
    """
    # First, because the dedup marker also stores the subject.
    subject = redact_secrets(subject)
    body = redact_secrets(body)
    if html:
        html = redact_secrets(html)
    bucket = dedup_bucket or DEFAULT_EMAIL_DEDUP_BUCKET
    marker_key: str | None = None
    if dedup_key:
        marker_key = _dedup.marker_key(dedup_key, marker_prefix=EMAIL_DEDUP_MARKER_PREFIX)
        within_window, reason = _dedup.check_marker(
            bucket, marker_key, dedup_window_min=dedup_window_min,
        )
        if within_window:
            logger.info(
                "send_email: skipped send for dedup_key=%r (%s)", dedup_key, reason,
            )
            return True

    sender = sender or get_secret("EMAIL_SENDER", required=False, default="") or ""
    to = _resolve_recipients(recipients)
    if not sender or not to:
        logger.warning(
            "Email not configured — EMAIL_SENDER=%s recipients=%s",
            "set" if sender else "MISSING",
            "set" if to else "MISSING",
        )
        return False

    app_password = (
        get_secret("GMAIL_APP_PASSWORD", required=False, default="") or ""
    ).replace(" ", "")

    if app_password:
        sent = _send_via_gmail(
            sender=sender, recipients=to, subject=subject,
            plain_body=body, html=html, app_password=app_password,
        )
    else:
        region = (
            region
            or get_secret("AWS_REGION", required=False, default="")
            or DEFAULT_AWS_REGION
        )
        sent = _send_via_ses(
            sender=sender, recipients=to, subject=subject,
            plain_body=body, html=html, region=region,
        )

    if sent and marker_key and dedup_key:  # marker_key is set only when dedup_key is truthy
        _dedup.write_marker(
            bucket, marker_key, dedup_key=dedup_key, message_preview=subject,
        )

    return sent
