"""Tiny JSON-over-HTTP helper (stdlib only). Tests replace `post_json`."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .errors import ProviderError


def post_json(url: str, payload: dict, headers: dict[str, str], timeout: float = 60.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise ProviderError(f"HTTP {exc.code} from {url}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"request to {url} failed: {exc}") from exc
    except ValueError as exc:
        raise ProviderError(f"{url} returned invalid JSON") from exc
