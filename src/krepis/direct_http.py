"""Opens a URL with no ambient forward proxy and no redirects, so the named host is the only hop.

For callers whose URL is checked once (a loopback-only setting, for example): a followed redirect, or a proxy
from the environment, would send the request somewhere that check never saw. A redirect is refused as an
`HTTPError` with its status code."""
from __future__ import annotations

import urllib.error
import urllib.request
from email.message import Message
from http.client import HTTPResponse
from typing import IO, Optional, Union, cast


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
                         headers: Message, newurl: str) -> Optional[urllib.request.Request]:
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


def open_direct(request: Union[str, urllib.request.Request], timeout: float) -> HTTPResponse:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return cast(HTTPResponse, opener.open(request, timeout=timeout))
