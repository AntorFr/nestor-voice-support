"""Run the app.

There is nothing to configure for the stock wake words: the port is fixed,
the verifier is whichever one finds its models, and what Home Assistant
needs to know it asks for.

Custom wake words, and keeping their audio, are configured here. Every
option that a container is likely to set has an environment variable; the
drain token has nothing else, so that it never shows in a process list.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from pathlib import Path

from aiohttp import web

from . import NAME, __version__, drain, vad
from .capture import CaptureStore
from .custom import CompositeVerifier, CustomVerifier, parse_wake_words
from .micro import DEFAULT_EXTRA_MS, Manifest, MicroModel, MicroVerifier, ModelError
from .downloads import default_models_dir, ensure_model
from .mdns import Advertiser
from .server import build_app
from .verify import SPLIT_PLACED, SPLITS, Verifier, load_verifier

_LOGGER = logging.getLogger(__name__)

DEFAULT_PORT = 10900
DEFAULT_DRAIN_PORT = 8788

WAKE_WORD_SEPARATOR = ";"
"""Between phrases in ``CUSTOM_WAKE_WORDS`` and paths in ``JUDGE_MODELS``: a
phrase may hold a comma or a slash ("Ok Nestor / Dis Nestor"), not this."""

_DIR = Path(__file__).parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="voice")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--wake-config",
        default=str(_DIR / "wake.yaml"),
        help="Wake word verifier configuration",
    )
    parser.add_argument(
        "--train-dir",
        help="Where wake word decoding graphs are built (default: beside the config)",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=SPLIT_PLACED,
        help=(
            "Which boundary to send back for speech-to-text to start at: "
            "placed (default) where Parakeet's CTC head ends the wake phrase, "
            "kaldi where the Kaldi decode aligned its end, none the "
            "satellite's own"
        ),
    )
    parser.add_argument(
        "--models-dir",
        help=(
            "Where Parakeet's CTC model is downloaded to (default: /data/models"
            " in the app, var/models beside it otherwise)"
        ),
    )
    parser.add_argument(
        "--no-ctc",
        action="store_true",
        help="Verify with Kaldi alone: no second opinion, no CTC download",
    )
    parser.add_argument(
        "--build-graphs",
        action="store_true",
        help=(
            "Build the decoding graphs for every configured wake word and"
            " exit. The image is built this way so that it can ship without"
            " the trainer"
        ),
    )
    parser.add_argument(
        "--no-mdns",
        action="store_true",
        help=(
            "Do not advertise on the local network. An app installed by the"
            " Supervisor is found through it instead"
        ),
    )
    parser.add_argument(
        "--custom-wake-word",
        action="append",
        default=_split(os.environ.get("CUSTOM_WAKE_WORDS")),
        metavar="PHRASE",
        help=(
            "A wake word to announce and accept without verifying it, named"
            " by the phrase the satellite reports (its model's wake_word)."
            " Repeatable; CUSTOM_WAKE_WORDS holds several, separated by"
            f" '{WAKE_WORD_SEPARATOR}'"
        ),
    )
    parser.add_argument(
        "--judge-model",
        action="append",
        default=_split(os.environ.get("JUDGE_MODELS")),
        metavar="MANIFEST",
        help=(
            "A microWakeWord manifest (the JSON ESPHome reads, its TFLite"
            " beside it) whose wake word is verified with that model and the"
            " manifest's cutoff and window. Repeatable; JUDGE_MODELS holds"
            f" several, separated by '{WAKE_WORD_SEPARATOR}'"
        ),
    )
    parser.add_argument(
        "--judge-cutoff",
        type=float,
        default=_float(os.environ.get("JUDGE_CUTOFF")),
        help="Overrides every judge manifest's probability_cutoff (env JUDGE_CUTOFF)",
    )
    parser.add_argument(
        "--judge-window",
        type=int,
        default=_int(os.environ.get("JUDGE_WINDOW")),
        help="Overrides every judge manifest's sliding_window_size (env JUDGE_WINDOW)",
    )
    parser.add_argument(
        "--judge-extra-ms",
        type=int,
        default=int(os.environ.get("JUDGE_EXTRA_MS", str(DEFAULT_EXTRA_MS))),
        help=(
            "How far past the detection a judge looks before refusing, in ms"
            f" (env JUDGE_EXTRA_MS, default {DEFAULT_EXTRA_MS})"
        ),
    )
    parser.add_argument(
        "--captures-dir",
        default=os.environ.get("CAPTURES_DIR"),
        help=(
            "Keep the wake word audio of the custom and judged wake words"
            " here, and serve it on the drain port (env CAPTURES_DIR). Unset:"
            " nothing is kept"
        ),
    )
    parser.add_argument(
        "--capture-tail-ms",
        type=int,
        default=int(os.environ.get("CAPTURE_TAIL_MS", "0")),
        help=(
            "Audio kept past the detection, in ms (env CAPTURE_TAIL_MS,"
            " default 0: the window ends where the satellite fired)"
        ),
    )
    parser.add_argument(
        "--drain-port",
        type=int,
        default=int(os.environ.get("DRAIN_PORT", str(DEFAULT_DRAIN_PORT))),
        help=(
            "Port of the API that hands the kept audio over and deletes it,"
            " and replaces a judge's model"
            f" (env DRAIN_PORT, default {DEFAULT_DRAIN_PORT}). Its token, if"
            " any, is read from DRAIN_TOKEN"
        ),
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    asyncio.run(_run(args))


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(WAKE_WORD_SEPARATOR) if part.strip()]


def _float(value: str | None) -> float | None:
    return float(value) if value else None


def _int(value: str | None) -> int | None:
    return int(value) if value else None


def _judges(args: argparse.Namespace) -> MicroVerifier | None:
    models: list[MicroModel] = []
    for path in args.judge_model:
        try:
            manifest = Manifest.load(Path(path), args.judge_cutoff, args.judge_window)
        except ModelError:
            _LOGGER.exception("Cannot use %s; its wake word will not be announced", path)
            continue
        models.append(MicroModel(manifest))
    return MicroVerifier(models, extra_ms=args.judge_extra_ms) if models else None


async def _run(args: argparse.Namespace) -> None:
    verifier = load_verifier(
        Path(args.wake_config) if args.wake_config else None,
        Path(args.train_dir) if args.train_dir else None,
        split=args.split,
    )
    custom_words = [] if args.build_graphs else parse_wake_words(args.custom_wake_word)
    judges = None if args.build_graphs else _judges(args)
    if judges is not None or custom_words:
        # The first that knows a wake word answers for it: a judged wake word
        # is judged even if it is listed as a custom one too.
        verifier = CompositeVerifier(
            [verifier]
            + ([judges] if judges is not None else [])
            + ([CustomVerifier(custom_words)] if custom_words else [])
        )
    try:
        await verifier.start()
    except Exception:  # pylint: disable=broad-except
        # Better to serve an app that verifies nothing than to leave Home
        # Assistant waiting on a container that restarts forever.
        _LOGGER.exception("Verifier failed to start; nothing will be verified")
        from .verify import NoVerifier

        verifier = NoVerifier()

    words = ", ".join(w.id for w in verifier.wake_words)
    _LOGGER.info("Verifying: %s", words or "(nothing)")

    if args.build_graphs:
        # start() built them on the way past; nothing else here is wanted.
        await verifier.stop()
        if not verifier.wake_words:
            raise SystemExit("No wake words were built")
        return

    began = time.monotonic()
    vad.preload()
    _LOGGER.debug("Detectors ready in %.0f ms", (time.monotonic() - began) * 1000)

    # Only what loaded is judged, kept, and offered for replacement.
    judged = judges.models if judges is not None else []
    kept = [w.id for w in custom_words] + [m.wake_word.id for m in judged]
    capture = None
    if args.captures_dir and kept:
        capture = CaptureStore(Path(args.captures_dir), kept, tail_ms=args.capture_tail_ms)
        _LOGGER.info("Keeping the wake word audio of %s in %s", ", ".join(kept), capture.root)
    elif args.captures_dir:
        _LOGGER.warning("CAPTURES_DIR is set but no custom wake word is: nothing is kept")

    drain_runner = None
    if (capture is not None) or judged:
        drain_runner = await drain.start(
            capture.root if capture is not None else None,
            args.host,
            args.drain_port,
            os.environ.get("DRAIN_TOKEN") or None,
            judged,
        )

    app = build_app(verifier, NAME, __version__, capture=capture)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    _LOGGER.info("%s %s listening on %s:%s", NAME, __version__, args.host, args.port)

    advertiser = None
    if not args.no_mdns:
        advertiser = Advertiser(args.port)
        await advertiser.start()

    # Served from the start: until the model is downloaded and loaded,
    # wake words are verified with Kaldi alone.
    ctc_task = None
    if verifier.wake_words and not args.no_ctc:
        models_dir = Path(args.models_dir) if args.models_dir else default_models_dir(_DIR)
        ctc_task = asyncio.create_task(_attach_ctc(verifier, models_dir), name="voice-ctc")

    try:
        await asyncio.Event().wait()
    finally:
        if ctc_task is not None:
            ctc_task.cancel()
        if advertiser is not None:
            await advertiser.stop()
        await runner.cleanup()
        if drain_runner is not None:
            await drain_runner.cleanup()
        await verifier.stop()


async def _attach_ctc(verifier: Verifier, models_dir: Path) -> None:
    """Download Parakeet's CTC model if it is not there, and hand it over."""
    folder = await ensure_model(models_dir)
    try:
        from .ctc_wake import CtcWake

        began = time.monotonic()
        ctc = await asyncio.to_thread(
            CtcWake.load, folder, [w.id for w in verifier.wake_words]
        )
    except Exception:  # pylint: disable=broad-except
        _LOGGER.exception("Cannot load %s; verifying with Kaldi alone", folder)
        return
    verifier.attach_ctc(ctc)
    _LOGGER.info(
        "Second opinion and placement ready (%.1f s)", time.monotonic() - began
    )


if __name__ == "__main__":
    main()
