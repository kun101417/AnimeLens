"""Distinguish transient transport outages from unusable individual images."""
import math
import time

import httpx


def retryable_source_error(error):
    if isinstance(error,(httpx.TimeoutException,httpx.NetworkError,httpx.ProxyError,httpx.RemoteProtocolError)):
        return True
    return isinstance(error,httpx.HTTPStatusError) and error.response.status_code in {408,429,500,502,503,504}


def call_with_retry(fn, *, attempts=3, base_delay=1.0, sleep=time.sleep, before_retry=None):
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("attempts must be an int >= 1")
    if isinstance(base_delay, bool) or not isinstance(base_delay, (int, float)) or not math.isfinite(base_delay) or base_delay < 0:
        raise ValueError("base_delay must be a finite number >= 0")

    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except (KeyboardInterrupt, InterruptedError, SystemExit):
            raise
        except Exception as error:
            if not retryable_source_error(error) or attempt == attempts:
                raise
            if before_retry is not None:
                before_retry()
            delay = base_delay * (2 ** (attempt - 1))
            if delay > 0:
                sleep(delay)
