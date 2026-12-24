"""AnimeLens source payload validation and decoding."""
import httpx


class SourcePayloadError(ValueError):
    """Raised when a source response payload violates the expected contract."""


def _safe_location(url) -> str:
    """Return only scheme-less host+path of an httpx.URL (no query/userinfo)."""
    u = httpx.URL(url)
    return f"{u.host}{u.path}"


def validate_payload(value, expected_type, url, status="cache"):
    """Validate decoded JSON value against expected_type; return value unchanged."""
    if expected_type is not None and expected_type not in (dict, list):
        raise ValueError("expected_type must be None, dict, or list")
    if expected_type is not None and not isinstance(value, expected_type):
        actual = type(value).__name__
        raise SourcePayloadError(
            f"Invalid payload from {_safe_location(url)} (status={status}): "
            f"expected {expected_type.__name__}, got {actual}"
        )
    return value


def decode_payload(response, expected_type=None):
    """Raise for HTTP status, decode JSON, then validate against expected_type."""
    response.raise_for_status()
    url = str(response.request.url)
    try:
        value = response.json()
    except ValueError as exc:
        raise SourcePayloadError(
            f"Invalid JSON from {_safe_location(url)} "
            f"(HTTP {response.status_code})"
        ) from exc
    return validate_payload(value, expected_type, url, status=response.status_code)
