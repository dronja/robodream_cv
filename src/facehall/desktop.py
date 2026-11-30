"""The desktop app: the web interface of ``facehall ui`` in a window of its own, photos only (D45).

The window is pywebview: WebView2 on Windows, WebKit on macOS and Qt WebEngine on Linux. It
shows the page of ``facehall ui`` (D41), served by the same FastAPI app on a loopback port in a
thread of this process, with a session key in the address. The differences from ``facehall ui``:

- photos only: videos are not listed, not taken from folders and not offered;
- the restoration models are ONNX files run by ONNX Runtime on the CPU, without PyTorch (D34):
  ``x4.onnx`` and ``x8.onnx`` in the models folder of the user (``models_dir``), or in
  ``$FACEHALL_MODELS``, else in ``models/`` next to the built app (the Debian package, D46);
- the YuNet face detector comes with the built app, or from the same models folder;
- native file and folder dialogs, which the page asks its server for (``chooser``);
- a fixed port (``ui.desktop_port``), so the window's origin, and the settings the page keeps
  in its storage, stay the same between starts; a free port if it is taken;
- closing the window during a run asks first, then cancels the run;
- on Linux the built app writes its own menu launcher (``--install-launcher``), with the paths
  of the machine it runs on.

Run it with ``python -m facehall.desktop`` in an environment with the ``desktop`` dependency
group, or build it with ``scripts/build_desktop.py`` (PyInstaller, local builds only).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import locale
import logging
import os
import re
import secrets
import shutil
import socket
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from facehall import __version__
from facehall.ui.app import Chooser, Settings
from facehall.ui.batches import Batches

if TYPE_CHECKING:
    import uvicorn
    from fastapi import FastAPI

    from facehall.pipeline import PipelineConfig

logger = logging.getLogger("facehall.desktop")

NAME = "facehall"
# The launcher's file and icon name on Linux: the executable's name, given to Qt as the desktop
# file name, so that the desktop matches the window (Wayland app id, X11 class) with the launcher.
LAUNCHER = "facehall-desktop"
WINDOW_SIZE = (1280, 880)  # px; the page is responsive down to a phone's width
MIN_SIZE = (420, 560)
PHOTO_PATTERNS = ("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff")  # enhance.INPUT_SUFFIXES
DEFAULT_PIPELINE = Path("configs/pipeline/default.yaml")

# The few texts of the native dialogs; the page has its own (i18n.json).
TEXTS = {
    "en": {
        "busy": "Photos are still being enhanced. Quit and cancel the run?",
        "quit": "Quit",
        "cancel": "Cancel",
        "open_files": "Choose photos",
        "open_folder": "Choose a folder",
    },
    "uk": {
        "busy": "Фото ще покращуються. Вийти й скасувати запуск?",
        "quit": "Вийти",
        "cancel": "Скасувати",
        "open_files": "Виберіть фото",
        "open_folder": "Виберіть папку",
    },
}


# --- places ---------------------------------------------------------------------------------


def data_home() -> Path:
    """The user's data folder of the freedesktop specifications (Linux)."""
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def data_dir() -> Path:
    """The app's folder of the user: models, the window's storage and the log."""
    home = Path.home()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = home / "Library" / "Application Support"
    else:
        base = data_home()
    return base / NAME


def models_dir() -> Path:
    """Where the ONNX models are looked for: ``$FACEHALL_MODELS``, or ``<data_dir>/models``."""
    found = os.environ.get("FACEHALL_MODELS")
    return Path(found).expanduser() if found else data_dir() / "models"


def app_models_dir() -> Path | None:
    """``models/`` next to the built app's executable (the Debian package puts the reference
    models there, D46), or None when running from the source."""
    if bundle_dir() is None:
        return None
    return Path(sys.executable).resolve().parent / "models"


def model_path(scale: int) -> Path:
    """The ONNX model of ``scale``: the user's models folder first, so that a model there
    replaces the app's own; else the app's; else the user's path, which the page names."""
    name = f"x{scale}.onnx"
    user = models_dir() / name
    app = app_models_dir()
    if not user.is_file() and app is not None and (app / name).is_file():
        return app / name
    return user


def bundle_dir() -> Path | None:
    """The files of a PyInstaller build, or None when running from the source."""
    found = getattr(sys, "_MEIPASS", None)
    return Path(found) if getattr(sys, "frozen", False) and found else None


def app_icon() -> Path | None:
    """The app's icon: built in, or the repository's when running from the source."""
    bundle = bundle_dir()
    found = bundle / "icon.png" if bundle is not None else Path("desktop/icon.png")
    return found if found.is_file() else None


def default_pipeline() -> Path:
    """The pipeline config: the one built into the app, or the repository's."""
    bundle = bundle_dir()
    return bundle / DEFAULT_PIPELINE if bundle is not None else DEFAULT_PIPELINE


def detector_weights() -> Path | None:
    """The YuNet weights: ``$FACEHALL_WEIGHTS`` if set, else the copy built into the app, else
    the models folder; None leaves the config's default (``facehall.weights``)."""
    from facehall.weights import YUNET_FILE, yunet_weights

    if "FACEHALL_WEIGHTS" in os.environ:
        return None
    candidates = [models_dir() / YUNET_FILE]
    bundle = bundle_dir()
    if bundle is not None:
        candidates.insert(0, bundle / "weights" / YUNET_FILE)
    for path in candidates:
        if path.is_file():
            return path
    return None if yunet_weights().is_file() else candidates[-1]


def overrides() -> list[str]:
    """Config overrides of the app: the ONNX models (``model_path``), the detector weights."""
    found = [
        "models.backend=onnx",
        f"models.onnx_x4={model_path(4).as_posix()}",
        f"models.onnx_x8={model_path(8).as_posix()}",
    ]
    weights = detector_weights()
    if weights is not None:
        found.append(f"detector.weights={weights.as_posix()}")
    return found


def language() -> str:
    """ "uk" or "en", from the locale of the system."""
    names = [os.environ.get(v, "") for v in ("LC_ALL", "LC_MESSAGES", "LANG")]
    with contextlib.suppress(ValueError):  # a locale Python does not know
        names.append(locale.getlocale()[0] or "")
    return "uk" if any(n.lower().startswith(("uk", "ukrainian")) for n in names) else "en"


# --- the native dialogs ----------------------------------------------------------------------


def photo_filter(label: str) -> str:
    """A file-dialog filter of the photo suffixes, in both cases (GTK matches case)."""
    patterns = ";".join(f"*.{s};*.{s.upper()}" for s in PHOTO_PATTERNS)
    return f"{label} ({patterns})"


def chooser(window: Any) -> Chooser:
    """The page's native dialogs (``/api/choose``) through a pywebview window.

    pywebview's own bridge to the page builds its functions with ``new Function``, which the
    page's Content-Security-Policy forbids, so the page asks its server instead, and the server
    shows the dialog here; pywebview runs it on the window's thread.
    """
    import webview

    def choose(mode: str, start: Path, label: str) -> list[str]:
        folder = mode == "folder"
        result = window.create_file_dialog(
            webview.FileDialog.FOLDER if folder else webview.FileDialog.OPEN,
            directory=str(start),
            allow_multiple=not folder,
            file_types=() if folder else (photo_filter(label),),
        )
        if not result:
            return []
        return [result] if isinstance(result, str) else [str(p) for p in result]

    return choose


# --- the server -------------------------------------------------------------------------------


def bind(host: str, port: int) -> socket.socket:
    """A listening socket on ``port``, or on a free port when it is taken."""
    for candidate in (port, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if os.name == "posix":  # a port left in TIME_WAIT by the last start; never a live one
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, candidate))
        except OSError:
            sock.close()
            if candidate == 0:
                raise
            logger.info("port %d is taken: a free one (the page's settings are not kept)", port)
            continue
        sock.listen(64)
        return sock
    raise AssertionError("unreachable")


def serve(
    app: FastAPI, sock: socket.socket, timeout: float = 30.0
) -> tuple[uvicorn.Server, threading.Thread]:
    """Run ``app`` on ``sock`` in a thread; return once it accepts requests."""
    import uvicorn

    config = uvicorn.Config(
        app,
        log_config=None,
        access_log=False,
        server_header=False,
        loop="asyncio",
        http="h11",
        ws="none",
        lifespan="on",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, name="facehall-server", daemon=True
    )
    thread.start()
    deadline = time.monotonic() + timeout
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("the page's server did not start")
        time.sleep(0.02)
    return server, thread


# --- the window -------------------------------------------------------------------------------


def check_models(batches: Batches, settings: Settings) -> list[str]:
    """Run each available model once on a synthetic face, and the detector on the same image;
    a problem per failed step."""
    import numpy as np

    from facehall.align import CELEBA_TEMPLATE

    problems = []
    rng = np.random.default_rng(0)
    for scale, available in sorted(settings.scales.items()):
        if not available:
            logger.warning("self-check: no x%d model in %s", scale, settings.models_folder)
            continue
        try:
            enhancer = batches.load(scale)
            image = rng.integers(0, 256, (4 * enhancer.lr_size,) * 2 + (3,), dtype=np.uint8)
            offset = 1.5 * enhancer.lr_size
            points = CELEBA_TEMPLATE * enhancer.lr_size - 0.5 + offset
            given = enhancer.enhance(image, landmarks=[points])
            if not given.faces or not given.faces[0].restored:
                problems.append(f"x{scale}: the synthetic face was not restored")
            enhancer.enhance(image)  # the face detector
            logger.info("self-check: x%d restores, the detector runs", scale)
        except Exception as error:  # every failure is a finding here
            problems.append(f"x{scale}: {type(error).__name__}: {error}")
    return problems


def check_page(base: str, token: str) -> list[str]:
    """Fetch the page, its assets and its info as the window does; a problem per failure."""
    import json
    import urllib.request

    problems = []
    for path in ("/", "/static/app.js", "/static/app.css", "/static/i18n.json", "/api/info"):
        request = urllib.request.Request(base + path, headers={"X-Facehall-Token": token})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
            if path == "/api/info" and not json.loads(body).get("desktop"):
                problems.append("/api/info: not the desktop mode")
        except Exception as error:
            problems.append(f"{path}: {error}")
    return problems


def self_check(window: Any, base: str, token: str, batches: Batches, settings: Settings) -> bool:
    """``--self-check``: the window loads the page, the page's server answers, and the models
    and the detector run; then the window closes. For a build on a new machine."""
    problems = []
    try:
        if not window.events.loaded.wait(120):
            problems.append("the window did not load the page in 120 s")
        problems += check_page(base, token)
        problems += check_models(batches, settings)
    finally:
        window.destroy()
    for problem in problems:
        logger.error("self-check: %s", problem)
    if not problems:
        logger.info("self-check: passed")
    return not problems


# --- the Linux launcher ----------------------------------------------------------------------


def launcher_files() -> tuple[Path, Path]:
    """The launcher and its icon in the user's menu and icon theme (Linux)."""
    home = data_home()
    return (
        home / "applications" / f"{LAUNCHER}.desktop",
        home / "icons" / "hicolor" / "512x512" / "apps" / f"{LAUNCHER}.png",
    )


def exec_value(path: Path) -> str:
    """``path`` as the program of an ``Exec`` key: quoted and escaped as the Desktop Entry
    Specification asks (quoting, then the escapes of a string value; ``%`` as ``%%``)."""
    text = str(path)
    if any(c in text for c in "\n\r\t"):
        raise ValueError(f"{text!r}: a launcher cannot name a path with line breaks or tabs")
    quoted = '"' + re.sub(r'([`"$\\])', r"\\\1", text) + '"'
    return quoted.replace("\\", "\\\\").replace("%", "%%")


def launcher_entry(executable: Path) -> str:
    """The ``.desktop`` file of the app at ``executable``. ``TryExec`` hides the launcher once
    the app's folder is moved or deleted."""
    program = str(executable).replace("\\", "\\\\")  # a string value's escape
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Version=1.5\n"
        f"Name={NAME}\n"
        "Comment=Restore small faces in photos (AI-enhanced: a plausible reconstruction)\n"
        f"TryExec={program}\n"
        f"Exec={exec_value(executable)}\n"
        f"Icon={LAUNCHER}\n"
        "Terminal=false\n"
        "Categories=Graphics;Photography;\n"
        f"StartupWMClass={LAUNCHER}\n"
    )


def install_launcher() -> list[Path]:
    """Add the built app, where it is now, to the user's applications menu (Linux)."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("the launcher is for Linux; on macOS use facehall.app")
    bundle = bundle_dir()
    if bundle is None:
        raise RuntimeError("only the built app writes its launcher (scripts/build_desktop.py)")
    entry, icon = launcher_files()
    for path in (entry, icon):
        path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundle / "icon.png", icon)
    entry.write_text(launcher_entry(Path(sys.executable).resolve()), encoding="utf-8")
    return [entry, icon]


def remove_launcher() -> list[Path]:
    """Remove the launcher and its icon; returns the files removed."""
    removed = [path for path in launcher_files() if path.is_file()]
    for path in removed:
        path.unlink()
    return removed


def setup_logging() -> None:
    """Log to stderr, or to ``<data_dir>/desktop.log`` where a windowed app has none."""
    handler: logging.Handler
    if sys.stderr is None:
        data_dir().mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(data_dir() / "desktop.log", encoding="utf-8")
    else:
        handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    )
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def run_desktop(
    *,
    pipeline: Path | None = None,
    extra: Sequence[str] = (),
    gui: str | None = None,
    debug: bool = False,
    check: bool = False,
) -> int:
    """Open the window and serve its page until the window is closed; ``check``: the
    self-check (``self_check``), whose result is the exit code."""
    try:
        import webview
    except ImportError as error:
        raise RuntimeError(
            "the desktop app needs pywebview and its window backend: "
            "python scripts/build_desktop.py --run (D45)"
        ) from error

    from facehall.config import load_config
    from facehall.pipeline import PipelineConfig
    from facehall.ui import create_app, prepare

    pipeline = pipeline or default_pipeline()
    config: PipelineConfig = load_config(pipeline, PipelineConfig, [*overrides(), *extra])
    batches, settings = prepare(config, pipeline, "cpu", videos=False, desktop=True)
    # a missing model belongs in the user's folder, even when the other one is the app's
    settings = dataclasses.replace(settings, models_folder=models_dir())
    logger.info(
        "facehall %s, models: %s", __version__, ", ".join(str(model_path(s)) for s in (4, 8))
    )
    token = secrets.token_urlsafe(24)
    host = "127.0.0.1"
    sock = bind(host, config.ui.desktop_port)
    base = f"http://{host}:{sock.getsockname()[1]}"
    url = f"{base}/#token={token}"
    texts = TEXTS[language()]
    window = webview.create_window(  # shown by webview.start, once the server runs
        NAME,
        url,
        width=WINDOW_SIZE[0],
        height=WINDOW_SIZE[1],
        min_size=MIN_SIZE,
        background_color="#FEF7FF",  # the page's light surface, shown while it loads
    )
    app = create_app(batches, settings, config.ui, token=token, chooser=chooser(window))
    server, thread = serve(app, sock)

    def closing() -> None:  # runs before the window reads confirm_close, on every platform
        window.confirm_close = batches.busy()

    window.events.closing += closing
    storage = data_dir() / "webview"
    storage.mkdir(parents=True, exist_ok=True)
    if gui is None and sys.platform.startswith("linux"):
        gui = "qt"  # the environment has PySide6, not PyGObject (pyproject.toml, D45)
    if gui == "qt":
        with contextlib.suppress(ImportError):  # before pywebview creates the Qt application
            from qtpy.QtGui import QGuiApplication

            QGuiApplication.setDesktopFileName(LAUNCHER)
    icon = app_icon()
    passed: list[bool] = []
    webview.start(
        (lambda: passed.append(self_check(window, base, token, batches, settings)))
        if check
        else None,
        gui=gui,
        debug=debug,
        private_mode=False,  # keeps the page's settings (its origin: the fixed port)
        storage_path=str(storage),
        icon=str(icon) if icon is not None else None,
        localization={
            "global.quitConfirmation": texts["busy"],
            "global.quit": texts["quit"],
            "global.cancel": texts["cancel"],
            "linux.openFiles": texts["open_files"],
            "linux.openFile": texts["open_files"],
            "linux.openFolder": texts["open_folder"],
        },
    )
    server.should_exit = True  # its lifespan closes the batches: up to 10 s for a running photo
    thread.join(30)
    if check:
        return 0 if passed == [True] else 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="facehall-desktop",
        description="facehall in a window of its own: photos only (D45).",
    )
    parser.add_argument("--version", action="version", version=f"facehall {__version__}")
    parser.add_argument(
        "--pipeline",
        type=Path,
        help=f"pipeline config (default: the built-in one, or {DEFAULT_PIPELINE})",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. ui.output=~/enhanced (repeatable)",
    )
    parser.add_argument("--gui", help="pywebview backend, e.g. qt or gtk (default: its choice)")
    parser.add_argument("--debug", action="store_true", help="the web inspector of the window")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="open the window, check the page, the models and the detector, then quit; "
        "exit code 0 if all work",
    )
    launcher = parser.add_mutually_exclusive_group()
    launcher.add_argument(
        "--install-launcher",
        action="store_true",
        help="Linux: add this app, where it is now, to the applications menu, then quit",
    )
    launcher.add_argument(
        "--remove-launcher", action="store_true", help="Linux: remove that launcher, then quit"
    )
    args = parser.parse_args(argv)
    setup_logging()
    try:
        if args.install_launcher or args.remove_launcher:
            written = install_launcher() if args.install_launcher else remove_launcher()
            verb = "written" if args.install_launcher else "removed"
            for path in written:
                print(f"{verb}: {path}")
            if not written:
                print("no launcher to remove")
            return 0
        return run_desktop(
            pipeline=args.pipeline,
            extra=args.overrides,
            gui=args.gui,
            debug=args.debug,
            check=args.self_check,
        )
    except (RuntimeError, FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
