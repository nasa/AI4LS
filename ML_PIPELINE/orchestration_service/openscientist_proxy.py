# src/openscientist_proxy.py
"""
Pass-through to a self-hosted OpenScientist (openscientist_service/), so the notebook can reach it through the
orchestration's address while OpenScientist itself stays on the internal Docker network.

    notebook -> http://<orchestration>/openscientist/api/v1/...  ->  http://openscientist:8080/api/v1/...

Only the REST API (/api/v1/...) is forwarded: not the web pages or the login. The caller's own
"Authorization: Bearer name:secret" key is passed on unchanged; OpenScientist checks it. Nothing is stored or
logged except method, path and status.

OPENSCIENTIST_INTERNAL_URL (default http://openscientist:8080): where OpenScientist answers on the Docker
network ("openscientist" is the alias start_openscientist.sh gives its web container on ml-pipeline-network).
Set it to an empty string to turn the route off.
"""
import http.client
import logging
import os
import urllib.error
import urllib.request

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

logger = logging.getLogger(__name__)
router = APIRouter()

_FORWARD_REQUEST = ("authorization", "content-type", "accept")
_FORWARD_RESPONSE = ("content-type", "content-disposition")
_TIMEOUT_S = float(os.environ.get("OPENSCIENTIST_PROXY_TIMEOUT_S", "600"))


def _target() -> str:
    return os.environ.get("OPENSCIENTIST_INTERNAL_URL", "http://openscientist:8080").rstrip("/")


@router.api_route("/openscientist/api/v1/{path:path}", methods=["GET", "POST", "DELETE", "PATCH"])
async def openscientist_api(path: str, request: Request):
    base = _target()
    if not base:
        return JSONResponse({"detail": "The OpenScientist pass-through is turned off "
                                       "(OPENSCIENTIST_INTERNAL_URL is empty)"}, status_code=404)
    url = f"{base}/api/v1/{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() in _FORWARD_REQUEST}
    req = urllib.request.Request(url, data=body or None, method=request.method, headers=headers)

    def call():
        try:
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as r:
                return r.status, r.read(), {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:            # OpenScientist's own error: pass it on as it is
            return e.code, e.read(), {k.lower(): v for k, v in e.headers.items()}

    import asyncio
    try:
        status, content, rh = await asyncio.get_running_loop().run_in_executor(None, call)
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        reason = getattr(e, "reason", e)
        if body and isinstance(reason, (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)):
            # OpenScientist answers a rejected key before reading an upload and then closes the
            # connection, so the client sees a reset instead of the 401. Ask again without a body
            # to get its real answer.
            probe = urllib.request.Request(f"{base}/api/v1/jobs?limit=1", method="GET",
                                           headers={k: v for k, v in headers.items() if k.lower() == "authorization"})

            def check():
                try:
                    with urllib.request.urlopen(probe, timeout=15) as r:
                        return r.status, b"", {}
                except urllib.error.HTTPError as he:
                    return he.code, he.read(), {k.lower(): v for k, v in he.headers.items()}
            try:
                pstatus, pcontent, prh = await asyncio.get_running_loop().run_in_executor(None, check)
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                pstatus = None
            if pstatus in (401, 403):
                logger.warning(f"OpenScientist pass-through: {request.method} /api/v1/{path}: "
                               f"connection reset; the API key was rejected ({pstatus})")
                return Response(content=pcontent, status_code=pstatus, media_type=prh.get("content-type"))
            logger.warning(f"OpenScientist pass-through: {request.method} /api/v1/{path}: connection reset "
                           f"during the upload ({e}); OpenScientist answers GET with {pstatus}")
            return JSONResponse({"detail": f"OpenScientist closed the connection during the upload ({e}). It is "
                                           f"reachable (a check answered {pstatus}), so look at its log: "
                                           f"docker logs --tail 40 openscientist-openscientist-1"},
                                status_code=502)
        logger.warning(f"OpenScientist pass-through: {request.method} /api/v1/{path}: unreachable ({e})")
        return JSONResponse({"detail": f"OpenScientist is not reachable from the orchestration service at {base} "
                                       f"(Docker-internal address; {e}). Is it running and attached to the "
                                       f"pipeline's network? See openscientist_service/README.md"},
                            status_code=502)
    logger.info(f"OpenScientist pass-through: {request.method} /api/v1/{path} -> {status}")
    return Response(content=content, status_code=status,
                    headers={k: v for k, v in rh.items() if k in _FORWARD_RESPONSE and k != "content-type"},
                    media_type=rh.get("content-type"))
