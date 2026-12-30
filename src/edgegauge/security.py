"""Protection for a server that is meant for the local machine only.

A page on any website can send requests to http://localhost. Without these checks it could
upload models or start benchmarks, and with DNS rebinding it could also read results.
"""

from __future__ import annotations

import contextlib
import json
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
HEADERS = [
    (
        b"content-security-policy",
        b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        b"connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; "
        b"frame-ancestors 'none'",
    ),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
]


class _BodyTooLarge(Exception):
    """Raised inside the application to make it stop reading the request."""


class LocalGuard:
    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: frozenset[str],
        max_body: int,
        upload_path: str,
        max_upload: int,
    ) -> None:
        self.app = app
        self.allowed_hosts = allowed_hosts
        self.max_body = max_body
        self.upload_path = upload_path
        self.max_upload = max_upload

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}

        host = hostname(headers.get("host", ""))
        if host not in self.allowed_hosts:
            await _refuse(
                send,
                403,
                "host_not_allowed",
                f"Host '{host}' is not allowed. Add it to EDGEGAUGE_ALLOWED_HOSTS if you trust it.",
            )
            return
        is_api = scope["path"].startswith("/api/")
        changes_something = scope["method"] not in SAFE_METHODS
        if (is_api and _from_other_site(headers)) or (
            changes_something and not _same_origin(headers)
        ):
            await _refuse(
                send, 403, "cross_origin", "Requests from other websites are not accepted."
            )
            return

        # JSON takes many times its size in memory, so only uploads may be large.
        limit = self.max_upload if scope["path"] == self.upload_path else self.max_body
        too_large = ("request_too_large", f"The request is larger than {limit // 1024**2} MB.")
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > limit:
            await _refuse(send, 413, *too_large)
            return

        # A client can leave out the length or lie about it, so count the bytes as well.
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            if received > limit:
                return  # The framework turned our exception into its own answer. Drop it.
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *HEADERS]
            await send(message)

        with contextlib.suppress(_BodyTooLarge):
            await self.app(scope, limited_receive, guarded_send)
        if received > limit:
            await _refuse(send, 413, *too_large)


def hostname(host_header: str) -> str:
    """Host name without the port. Handles IPv6 addresses such as [::1]:8765."""
    try:
        return (urlsplit(f"//{host_header}").hostname or "").lower()
    except ValueError:
        return ""


def _from_other_site(headers: dict[str, str]) -> bool:
    """Current browsers say where a request comes from. Tools such as curl send nothing."""
    return headers.get("sec-fetch-site", "none") not in {"same-origin", "none"}


def _same_origin(headers: dict[str, str]) -> bool:
    """Browsers always send Origin with a POST from another site."""
    origin = headers.get("origin")
    try:
        return origin is None or urlsplit(origin).netloc.lower() == headers.get("host", "").lower()
    except ValueError:
        return False


async def _refuse(send: Send, status: int, code: str, message: str) -> None:
    body = json.dumps({"error": {"code": code, "message": message, "details": {}}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *HEADERS,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
