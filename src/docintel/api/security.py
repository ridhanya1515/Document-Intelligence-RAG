"""Security helpers: secret-redacting logging and optional bearer token auth."""

from __future__ import annotations

import logging
import re
import secrets

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_API_KEY_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{20,})")
_bearer_scheme = HTTPBearer(auto_error=False)


class SecretRedactingFilter(logging.Filter):
    """Mask API key substrings before log lines are emitted."""

    def __init__(self, secret_values: list[str] | None = None) -> None:
        super().__init__()
        self._secrets = [s for s in (secret_values or []) if s]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", msg)
        for sec in self._secrets:
            if sec in redacted:
                redacted = redacted.replace(sec, "[REDACTED_SECRET]")
        record.msg = redacted
        record.args = ()
        return True


def configure_logging(secret_values: list[str] | None = None) -> None:
    """Configure application logging with secret redaction."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    filt = SecretRedactingFilter(secret_values)
    for handler in root.handlers:
        handler.addFilter(filt)


def verify_api_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> None:
    """Require Bearer token only when DOCINTEL_API_TOKEN is configured."""
    expected = getattr(request.app.state, "api_token", "") or ""
    if not expected:
        return
    if credentials is None or not secrets.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API bearer token.",
        )
