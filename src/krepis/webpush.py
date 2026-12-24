"""Send Web Push notifications, signed with a VAPID key.

:func:`send_push` never raises: a failed notification must not stop the caller. It needs
the ``webpush`` extra; without it, it logs a warning and returns False.

The key pair comes from the secrets ``WEBPUSH_VAPID_PUBLIC_KEY`` and
``WEBPUSH_VAPID_PRIVATE_KEY``. Create one with ``vapid --gen`` (package ``py_vapid``).
A caller that needs its own identity passes its keys. Subscriptions are stored by the
caller.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Final, Mapping

from krepis import fleet_events
from krepis.secrets import get_secret

logger = logging.getLogger(__name__)

VAPID_SUBJECT_DEFAULT: Final[str] = "mailto:ops@nousergon.com"

try:
    # pywebpush is an optional extra and ships no stubs; its names are untyped.
    from pywebpush import (  # pyright: ignore[reportMissingImports]
        WebPushException,  # pyright: ignore[reportUnknownVariableType]
        webpush as _webpush,  # pyright: ignore[reportUnknownVariableType]
    )
except ImportError:  # pragma: no cover - exercised via the "not installed" test
    _webpush = None
    WebPushException = None


def send_push(
    subscription: Mapping[str, Any],  # pyright: ignore[reportExplicitAny]
    *,
    title: str,
    body: str,
    url: str | None = None,
    tag: str | None = None,
    vapid_public_key: str | None = None,
    vapid_private_key: str | None = None,
    vapid_subject: str | None = None,
) -> bool:
    """Send one notification. Returns True if the push service accepted it.

    Returns False when ``pywebpush`` or the private key is missing, or the send
    failed. Never raises.

    The service worker receives ``{"title", "body", "url", "tag"}`` as JSON;
    ``url`` and ``tag`` are present also when they are ``None``.

    :param subscription: The browser's ``PushSubscription.toJSON()`` object.
    :param title: Title.
    :param body: Text.
    :param url: Page to open on a click.
    :param tag: Lets the client replace an earlier notification.
    :param vapid_public_key: Accepted for symmetry and not used; the public key
        is derived from the private one.
    :param vapid_private_key: Replaces the secret.
    :param vapid_subject: ``mailto:`` or ``https:`` URL of the sender. Defaults to
        the secret ``WEBPUSH_VAPID_SUBJECT``, then to
        :data:`VAPID_SUBJECT_DEFAULT`.
    """
    if _webpush is None:
        logger.warning(
            "Web Push not sent — pywebpush is not installed (install krepis[webpush])"
        )
        return False

    private_key = vapid_private_key or get_secret("WEBPUSH_VAPID_PRIVATE_KEY", required=False)
    if not private_key:
        logger.warning("Web Push not configured — WEBPUSH_VAPID_PRIVATE_KEY is MISSING")
        return False
    subject = (
        vapid_subject
        or get_secret("WEBPUSH_VAPID_SUBJECT", required=False)
        or VAPID_SUBJECT_DEFAULT
    )
    del vapid_public_key

    payload = json.dumps({"title": title, "body": body, "url": url, "tag": tag})

    ok = False
    try:
        _webpush(
            subscription_info=dict(subscription),
            data=payload,
            vapid_private_key=private_key,
            vapid_claims={"sub": subject},
        )
        ok = True
    except WebPushException as exc:  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]
        status = getattr(getattr(exc, "response", None), "status_code", "?")  # pyright: ignore[reportUnknownArgumentType]
        logger.warning("Web Push send failed (%s): %s", status, exc)  # pyright: ignore[reportUnknownArgumentType]

    if not fleet_events.emission_suppressed():
        fleet_events.emit_alert_event(
            origin="webpush.send_push",
            body=title,
            severity_raw=None,
            dedup_key=None,
            channels={"webpush": ok},
        )

    return ok
