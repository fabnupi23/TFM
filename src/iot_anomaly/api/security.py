"""API-key protection for administrative (destructive) endpoints."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from iot_anomaly.api.dependencies import get_settings_dep
from iot_anomaly.config import Settings

API_KEY_HEADER = "X-API-Key"
_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    provided: Annotated[str | None, Security(_api_key_header)],
) -> None:
    """Allow the request only if ``X-API-Key`` matches ``IOT_API_KEY``.

    When no key is configured the protected endpoints are disabled (fail closed).
    """
    if settings.api_key is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrative endpoints are disabled: set IOT_API_KEY to enable them",
        )
    expected = settings.api_key.get_secret_value()
    if provided is None or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )
