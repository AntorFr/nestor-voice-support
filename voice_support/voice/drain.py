"""Hand the captured clips over, then forget them: the drain API.

The app writes clips locally (``capture.py``); whatever trains the models
pulls them periodically, and only what it confirms it received is deleted.
The disk stays bounded and a failed transfer loses nothing.

It listens on a port of its own, so that the port Home Assistant uses can
stay unauthenticated and inside the cluster while this one is reachable
from wherever the training runs.

Routes:

``GET /captures``
    The clips on disk, as JSON.
``GET /captures/pull.tar``
    A gzipped tar of every clip (wav and json, under ``captures/``) plus a
    ``manifest.json`` listing their ids. The manifest freezes the set: a
    clip written during the transfer is not in it, so acknowledging the
    manifest cannot delete it.
``POST /captures/ack`` ``{"ids": [...]}``
    Deletes those clips and nothing else. Acknowledging an id that is
    already gone does nothing.

An id is the stem shared by a clip's ``.wav`` and ``.json``. With a token,
every request must carry ``Authorization: Bearer <token>``.
"""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import tarfile
from pathlib import Path
from typing import Any

from aiohttp import web

_LOGGER = logging.getLogger(__name__)


def _clips(root: Path) -> dict[str, Path]:
    """id -> path of its .wav, for every clip under ``root``."""
    if not root.is_dir():
        return {}
    return {path.stem: path for path in root.rglob("*.wav")}


def _describe(wav: Path) -> dict[str, Any]:
    sidecar = wav.with_suffix(".json")
    meta: dict[str, Any] = {}
    try:
        meta = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        pass
    size = wav.stat().st_size + (sidecar.stat().st_size if sidecar.exists() else 0)
    return {
        "id": wav.stem,
        "kind": meta.get("kind"),
        "device": meta.get("device"),
        "ts": meta.get("ts"),
        "duration_s": meta.get("duration_s"),
        "outcome": meta.get("outcome"),
        "bytes": size,
    }


def _archive(root: Path, clips: dict[str, Path]) -> bytes:
    ids = sorted(clips)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        manifest = json.dumps({"ids": ids}).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
        for clip_id in ids:
            wav = clips[clip_id]
            for path in (wav, wav.with_suffix(".json")):
                if path.exists():
                    tar.add(str(path), arcname=f"captures/{path.relative_to(root)}")
    return buffer.getvalue()


def _remove(root: Path, ids: list[str]) -> int:
    clips = _clips(root)
    removed = 0
    for clip_id in ids:
        wav = clips.get(str(clip_id))
        if wav is None:
            continue
        for path in (wav, wav.with_suffix(".json")):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError as err:
                _LOGGER.warning("Cannot delete %s: %s", path, err)
        removed += 1
        _prune_empty(wav.parent, root)
    return removed


def _prune_empty(directory: Path, root: Path) -> None:
    """Remove emptied directories upwards, never ``root`` or above it."""
    root = root.resolve()
    current = directory.resolve()
    while current != root and root in current.parents:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def make_app(root: Path, token: str | None = None) -> web.Application:
    root = Path(root)

    @web.middleware
    async def authorize(request: web.Request, handler: Any) -> web.StreamResponse:
        if token and not hmac.compare_digest(
            request.headers.get("Authorization", ""), f"Bearer {token}"
        ):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    async def list_captures(_request: web.Request) -> web.Response:
        clips = await asyncio.to_thread(
            lambda: [_describe(wav) for _, wav in sorted(_clips(root).items())]
        )
        return web.json_response({"count": len(clips), "captures": clips})

    async def pull(_request: web.Request) -> web.Response:
        clips = await asyncio.to_thread(_clips, root)
        data = await asyncio.to_thread(_archive, root, clips)
        return web.Response(
            body=data,
            headers={
                "Content-Type": "application/gzip",
                "Content-Disposition": 'attachment; filename="pull.tar.gz"',
                "X-Capture-Count": str(len(clips)),
            },
        )

    async def ack(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "invalid json"}, status=400)
        ids = body.get("ids") if isinstance(body, dict) else None
        if not isinstance(ids, list):
            return web.json_response({"error": "ids must be a list"}, status=400)
        removed = await asyncio.to_thread(_remove, root, ids)
        return web.json_response({"removed": removed, "requested": len(ids)})

    app = web.Application(middlewares=[authorize])
    app.add_routes(
        [
            web.get("/captures", list_captures),
            web.get("/captures/pull.tar", pull),
            web.post("/captures/ack", ack),
        ]
    )
    return app


async def start(root: Path, host: str, port: int, token: str | None) -> web.AppRunner:
    """Serve the drain API on the running loop; the caller cleans it up."""
    runner = web.AppRunner(make_app(root, token), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    _LOGGER.info(
        "Drain API on %s:%s for %s (%s)",
        host,
        port,
        root,
        "token required" if token else "no token",
    )
    return runner
