"""Adapt PostgreSQL URLs for the async ORM without weakening security options."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote, urlsplit

from sqlalchemy.engine import URL, make_url

_VALID_SSL_MODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})
_VALID_POSTGRES_DRIVERS = frozenset({"postgres", "postgresql", "postgresql+asyncpg"})
_LIBPQ_TIMEOUT_PATTERN = re.compile(r"\+?[0-9]+")


def _parse_libpq_query(raw_query: str) -> dict[str, list[str]]:
    """Parse a libpq URI query string using RFC 3986 percent-decoding only.

    Unlike ``urllib.parse.parse_qs`` (form-encoding), libpq treats ``+`` in
    query values as a literal plus sign rather than a space (use ``%20`` for
    spaces). Preserves empty values so blank options can be validated.
    """
    parsed: dict[str, list[str]] = {}
    if not raw_query:
        return parsed
    for segment in raw_query.split("&"):
        if not segment:
            continue
        if "=" in segment:
            raw_key, raw_value = segment.split("=", 1)
        else:
            raw_key, raw_value = segment, ""
        key = unquote(raw_key)
        value = unquote(raw_value)
        parsed.setdefault(key, []).append(value)
    return parsed


def _options_from_url_object(url: URL) -> dict[str, list[str]]:
    """Extract query options from an already-parsed SQLAlchemy ``URL``."""
    options: dict[str, list[str]] = {}
    for key, value in url.query.items():
        if isinstance(value, tuple):
            options[key] = list(value)
        else:
            options[key] = [value]
    return options


def _parse_connect_timeout(raw: str) -> float | None:
    """Translate libpq ``connect_timeout`` seconds for ``asyncpg.connect(timeout=...)``.

    libpq accepts non-negative decimal integers (with an optional leading ``+``),
    where ``0`` disables the timeout (wait indefinitely). ``asyncpg`` treats
    ``timeout=0`` as an immediate timeout and ``timeout=None`` as wait
    indefinitely, so ``0`` translates to ``None``.
    """
    if not _LIBPQ_TIMEOUT_PATTERN.fullmatch(raw):
        raise ValueError("Invalid connect_timeout in PostgreSQL URL")
    try:
        seconds = int(raw)
        timeout = float(seconds)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid connect_timeout in PostgreSQL URL") from exc
    if not math.isfinite(timeout):
        raise ValueError("Invalid connect_timeout in PostgreSQL URL")
    if seconds == 0:
        return None
    return timeout


def merge_asyncpg_connect_args(
    base: Mapping[str, Any] | None,
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge asyncpg ``connect_args``, combining ``server_settings`` without mutation.

    Explicit values in *override* win over *base*. A ``server_settings=None``
    entry is treated as an empty mapping (matching asyncpg's optional parameter)
    so URL-derived settings such as ``application_name`` merge cleanly.
    """
    merged: dict[str, Any] = dict(base or {})
    override_map = dict(override or {})

    has_base_settings = "server_settings" in merged
    has_override_settings = "server_settings" in override_map
    base_settings = merged.pop("server_settings", None)
    override_settings = override_map.pop("server_settings", None)

    merged.update(override_map)

    if base_settings is not None and not isinstance(base_settings, Mapping):
        raise TypeError("server_settings must be a mapping or None")
    if override_settings is not None and not isinstance(override_settings, Mapping):
        raise TypeError("server_settings must be a mapping or None")

    combined_settings: dict[str, Any] = {}
    if base_settings is not None:
        combined_settings.update(base_settings)
    if override_settings is not None:
        combined_settings.update(override_settings)

    if combined_settings:
        merged["server_settings"] = combined_settings
    elif has_override_settings and override_settings is None and not has_base_settings:
        merged["server_settings"] = None
    elif has_base_settings and base_settings is None and not has_override_settings:
        merged["server_settings"] = None

    return merged


def split_asyncpg_url(uri: str | URL) -> tuple[str, dict[str, Any]]:
    """Validate and adapt a PostgreSQL URL for SQLAlchemy's ``asyncpg`` dialect.

    Returns ``(normalized_url, connect_args)`` where:
    - ``sslmode`` is translated to ``ssl`` (preserving security validation and
      rejecting unsupported ``channel_binding``).
    - ``application_name`` is removed from the query string and returned under
      ``connect_args["server_settings"]["application_name"]``.
    - ``connect_timeout`` is validated, removed from the query string, and
      returned under ``connect_args["timeout"]`` (``0`` -> ``None``).
    """
    if isinstance(uri, URL):
        url = uri
        options = _options_from_url_object(uri)
    else:
        url = make_url(uri)
        # SQLAlchemy drops blank query values and decodes ``+`` as space;
        # validate libpq options against the raw query string first.
        options = _parse_libpq_query(urlsplit(uri).query)

    if url.drivername not in _VALID_POSTGRES_DRIVERS:
        raise ValueError("Expected a PostgreSQL URL for asyncpg")

    if "channel_binding" in options:
        raise ValueError("channel_binding is not supported by asyncpg")
    for key in ("ssl", "sslmode"):
        values = options.get(key)
        if values is not None and (len(values) != 1 or values[0] not in _VALID_SSL_MODES):
            raise ValueError(f"Invalid or repeated {key} in PostgreSQL URL")

    connect_args: dict[str, Any] = {}
    if "application_name" in options:
        values = options["application_name"]
        if len(values) != 1:
            raise ValueError("Repeated application_name in PostgreSQL URL")
        connect_args["server_settings"] = {"application_name": values[0]}

    if "connect_timeout" in options:
        values = options["connect_timeout"]
        if len(values) != 1:
            raise ValueError("Repeated connect_timeout in PostgreSQL URL")
        connect_args["timeout"] = _parse_connect_timeout(values[0])

    query = dict(url.query)
    if "sslmode" in query:
        mode = query.pop("sslmode")
        if "ssl" in query and query["ssl"] != mode:
            raise ValueError("Conflicting ssl and sslmode in PostgreSQL URL")
        query["ssl"] = mode
    query.pop("application_name", None)
    query.pop("connect_timeout", None)

    normalized = url.set(drivername="postgresql+asyncpg", query=query).render_as_string(hide_password=False)
    return normalized, connect_args


def normalize_asyncpg_url(uri: str) -> str:
    """Translate libpq SSL/connection options and strip asyncpg-incompatible query keys."""
    normalized, _ = split_asyncpg_url(uri)
    return normalized


def extract_asyncpg_connect_args(uri: str | URL) -> dict[str, Any]:
    """Extract asyncpg ``connect_args`` translated from libpq URL options."""
    _, connect_args = split_asyncpg_url(uri)
    return connect_args
