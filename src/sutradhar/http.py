"""Shared HTTP helper: JSON requests with retries and polite backoff."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import requests

from sutradhar.config import USER_AGENT

log = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 120
MAX_ATTEMPTS = 5
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """Raised when a request is rejected or still fails after all retries."""


def retry_delay(response: requests.Response | None, attempt: int) -> float:
    """Honour the server's Retry-After header, else back off exponentially."""
    if response is not None:
        retry_after = response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return float(retry_after)
    return float(min(2**attempt * 5, 120))


def post_json(
    url: str,
    data: dict[str, str],
    *,
    name: str,
    accept: str = "application/json",
    should_retry_payload: Callable[[dict], bool] | None = None,
) -> dict:
    """POST a form and return the decoded JSON body.

    Retries network errors, 429/5xx responses, truncated JSON, and any payload
    for which ``should_retry_payload`` returns True (for example a server that
    reports "busy, try later" inside an HTTP 200 body). Any other HTTP error is
    raised immediately, because retrying a rejected request will not help.
    """
    last_problem = "no attempt made"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = None
        try:
            response = requests.post(
                url,
                data=data,
                headers={"Accept": accept, "User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            last_problem = f"network error: {exc}"
        else:
            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError:
                    # Some endpoints cut a response short when they time out.
                    last_problem = "truncated or invalid JSON response"
                else:
                    if should_retry_payload is None or not should_retry_payload(payload):
                        return payload
                    last_problem = "server asked to retry later"
            elif response.status_code in RETRYABLE_STATUS:
                last_problem = f"HTTP {response.status_code}"
            else:
                raise FetchError(
                    f"request '{name}' rejected with HTTP {response.status_code}: {response.text[:500]}")
        if attempt < MAX_ATTEMPTS:
            delay = retry_delay(response, attempt)
            log.warning("request '%s' attempt %d failed (%s); retrying in %.0fs",
                        name, attempt, last_problem, delay)
            time.sleep(delay)
    raise FetchError(f"request '{name}' failed after {MAX_ATTEMPTS} attempts: {last_problem}")
