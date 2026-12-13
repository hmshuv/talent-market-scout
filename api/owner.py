"""Owner unlock for the public web app: one passcode turns on live search for one browser.

Why a signed cookie rather than a login: the deployment has no accounts, and the only person
who may spend the job-API credits is the owner. Entering OWNER_TOKEN sets an HttpOnly,
Secure, SameSite=Strict cookie that carries only its expiry and an HMAC over it, keyed from
the token, so the token never leaves the server, a cookie cannot be forged or extended, and
rotating the token signs every browser out. Without a valid cookie, live search is off.
"""

import hashlib
import hmac
import secrets
import time
from collections.abc import Callable

from pydantic import SecretStr

COOKIE = "scout_owner"
TTL_S = 12 * 3600
"""The cookie lasts one working day: a forgotten browser loses live access by itself."""
ATTEMPTS = 5
WINDOW_S = 900
"""Five wrong passcodes per address per 15 minutes: a mistyped passcode costs little, and a
20+ character token cannot be guessed at 480 tries a day."""
WRONG = "That passcode didn't work."
"""The one refusal, whether or not a token is configured: the page never reveals which."""

_UNSET = secrets.token_bytes(32)
"""Compared against when no token is set, so a refusal takes the same work either way."""


def _digest(text: str | bytes) -> bytes:
    """Hash first, so the comparison always sees 32 bytes and timing ignores the length."""
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).digest()


def matches(given: str, token: SecretStr | None) -> bool:
    """Constant-time check of a submitted passcode; always False when no token is set."""
    expected = _digest(token.get_secret_value()) if token else _UNSET
    return hmac.compare_digest(_digest(given), expected) and token is not None


def _signature(token: SecretStr, expires: int) -> str:
    key = _digest(b"scout-owner-cookie\0" + token.get_secret_value().encode())
    return hmac.new(key, f"owner:{expires}".encode(), hashlib.sha256).hexdigest()


def issue(token: SecretStr, clock: Callable[[], float] = time.time) -> str:
    """'<expiry>.<signature>': the cookie value for a browser that gave the right passcode."""
    expires = int(clock()) + TTL_S
    return f"{expires}.{_signature(token, expires)}"


def verify(
    cookie: str | None, token: SecretStr | None, clock: Callable[[], float] = time.time
) -> bool:
    """True for an unexpired cookie signed with the current token."""
    if not cookie or token is None:
        return False
    expiry, _, signature = cookie.partition(".")
    if not expiry.isdecimal() or len(expiry) > 12 or int(expiry) <= clock():
        return False
    return hmac.compare_digest(signature, _signature(token, int(expiry)))
