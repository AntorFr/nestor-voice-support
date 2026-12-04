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
``GET /model``
    The judge's model: its wake word, sha256, size and version.
``POST /model``
    Replaces the judge's model with the TFLite file in the body (version in
    ``X-Model-Version``). It is checked to load and score audio before it
    replaces anything, and judges from the next detection on.

An id is the stem shared by a clip's ``.wav`` and ``.json``. With several
judged wake words, ``?wake_word=<phrase or id>`` says which model is meant.
With a token, every request must carry ``Authorization: Bearer <token>``.
"""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import os
import tarfile
import tempfile
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from aiohttp import web

from . import micro
from .micro import MicroModel

_LOGGER = logging.getLogger(__name__)

MAX_MODEL_BYTES = 64 * 1024 * 1024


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


def _meta_path(model: MicroModel) -> Path:
    path = model.manifest.model_path
    return path.with_name(f"{path.stem}.meta.json")


def _model_info(model: MicroModel) -> dict[str, Any]:
    path = model.manifest.model_path
    info: dict[str, Any] = {
        "wake_word": model.manifest.wake_word,
        "exists": path.exists(),
        "path": str(path),
        "cutoff": model.manifest.probability_cutoff,
        "sliding_window": model.manifest.sliding_window_size,
    }
    if path.exists():
        info["bytes"] = path.stat().st_size
        info["sha256"] = model.sha256
    try:
        info["version"] = json.loads(_meta_path(model).read_text()).get("version")
    except (OSError, ValueError):
        info["version"] = None
    return info


def _replace_model(model: MicroModel, content: bytes, version: str) -> None:
    """Check, then swap the file in one rename, then reload. Blocking."""
    micro.validate(content)
    path = model.manifest.model_path
    handle, temp_name = tempfile.mkstemp(suffix=".incoming", dir=str(path.parent))
    try:
        with os.fdopen(handle, "wb") as temp:
            temp.write(content)
        os.replace(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    model.load()
    _meta_path(model).write_text(
        json.dumps(
            {
                "version": version,
                "sha256": model.sha256,
                "bytes": len(content),
                "received": datetime.now().astimezone().isoformat(),
            },
            indent=2,
        )
    )
    _LOGGER.info(
        "%s: new model %s%s",
        model.manifest.wake_word,
        model.sha256[:12],
        f" ({version})" if version else "",
    )


def make_app(
    root: Path | None, token: str | None = None, models: Sequence[MicroModel] = ()
) -> web.Application:
    root = Path(root) if root is not None else None
    models = list(models)

    def model_for(request: web.Request) -> MicroModel:
        wanted = request.query.get("wake_word")
        if wanted is None:
            if len(models) == 1:
                return models[0]
            raise web.HTTPBadRequest(
                text=json.dumps({"error": "name the model with ?wake_word=",
                                 "wake_words": [m.manifest.wake_word for m in models]}),
                content_type="application/json",
            )
        from .protocol import normalize_wake_word  # pylint: disable=import-outside-toplevel

        for model in models:
            if model.wake_word.id == normalize_wake_word(wanted):
                return model
        raise web.HTTPNotFound(
            text=json.dumps({"error": f"no judged wake word {wanted!r}"}),
            content_type="application/json",
        )

    @web.middleware
    async def authorize(request: web.Request, handler: Any) -> web.StreamResponse:
        if token and not hmac.compare_digest(
            request.headers.get("Authorization", ""), f"Bearer {token}"
        ):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    def clips() -> dict[str, Path]:
        return {} if root is None else _clips(root)

    async def list_captures(_request: web.Request) -> web.Response:
        clips_found = await asyncio.to_thread(clips)
        described = await asyncio.to_thread(
            lambda: [_describe(wav) for _, wav in sorted(clips_found.items())]
        )
        return web.json_response({"count": len(described), "captures": described})

    async def pull(_request: web.Request) -> web.Response:
        found = await asyncio.to_thread(clips)
        data = b"" if root is None else await asyncio.to_thread(_archive, root, found)
        return web.Response(
            body=data,
            headers={
                "Content-Type": "application/gzip",
                "Content-Disposition": 'attachment; filename="pull.tar.gz"',
                "X-Capture-Count": str(len(found)),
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
        removed = 0 if root is None else await asyncio.to_thread(_remove, root, ids)
        return web.json_response({"removed": removed, "requested": len(ids)})

    async def get_model(request: web.Request) -> web.Response:
        model = model_for(request)
        return web.json_response(await asyncio.to_thread(_model_info, model))

    async def post_model(request: web.Request) -> web.Response:
        model = model_for(request)
        content = await request.read()
        if not content:
            return web.json_response({"error": "empty body"}, status=400)
        version = request.headers.get("X-Model-Version", "")
        try:
            await asyncio.to_thread(_replace_model, model, content, version)
        except Exception as err:  # pylint: disable=broad-except
            # Whatever made it fail, the model in place is untouched.
            return web.json_response(
                {"error": f"refused: {type(err).__name__}: {err}"}, status=400
            )
        return web.json_response(
            {"ok": True, "sha256": model.sha256, "bytes": len(content), "version": version}
        )

    app = web.Application(middlewares=[authorize], client_max_size=MAX_MODEL_BYTES)
    app.add_routes(
        [
            web.get("/captures", list_captures),
            web.get("/captures/pull.tar", pull),
            web.post("/captures/ack", ack),
        ]
    )
    if models:
        app.add_routes([web.get("/model", get_model), web.post("/model", post_model)])
    return app


async def start(
    root: Path | None,
    host: str,
    port: int,
    token: str | None,
    models: Sequence[MicroModel] = (),
) -> web.AppRunner:
    """Serve the drain API on the running loop; the caller cleans it up."""
    runner = web.AppRunner(make_app(root, token, models), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    _LOGGER.info(
        "Drain API on %s:%s for %s%s (%s)",
        host,
        port,
        root or "no captures",
        f", models of {', '.join(m.manifest.wake_word for m in models)}" if models else "",
        "token required" if token else "no token",
    )
    return runner
