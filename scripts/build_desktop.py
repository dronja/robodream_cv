"""Build or run the desktop app (D45): photos only, in a window of its own.

Only the standard library and ``uv`` are needed to start it; it does not use the project's
environment (PyTorch), so it runs well with ``uv run --no-project``:

    uv run --no-project scripts/build_desktop.py            # build into dist/facehall-desktop/
    uv run --no-project scripts/build_desktop.py --check    # build, then run --self-check
    uv run --no-project scripts/build_desktop.py --run      # run from the source, no build

Steps:

1. ``uv sync --locked --only-group desktop`` into ``.venv-desktop`` (pywebview, its window
   backend, ONNX Runtime and PyInstaller; no PyTorch).
2. The YuNet face detector (MIT, D31): from ``--yunet``, ``$FACEHALL_WEIGHTS`` or the default
   weights folder; downloaded with its pinned checksum when missing.
3. PyInstaller with ``desktop/facehall-desktop.spec``: ``dist/facehall-desktop/`` (on macOS also
   ``dist/facehall.app``). The restoration models are not built in (D39); the app looks for
   ``x4.onnx`` and ``x8.onnx`` in its models folder (``docs/USAGE.md``).
4. On Linux, a launcher file ``facehall-desktop.desktop`` next to the executable.

Builds are local only (D13): nothing is uploaded or published.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-desktop"
SPEC = ROOT / "desktop" / "facehall-desktop.spec"
DIST = ROOT / "dist"
WORK = ROOT / "build" / "desktop"
NAME = "facehall-desktop"
YUNET_FILE = "face_detection_yunet_2026may.onnx"  # facehall.weights.YUNET_FILE


def env_python(env: Path = ENV) -> Path:
    """The Python of the desktop environment."""
    if sys.platform == "win32":
        return env / "Scripts" / "python.exe"
    return env / "bin" / "python"


def executable(dist: Path = DIST) -> Path:
    """The built app's executable."""
    suffix = ".exe" if sys.platform == "win32" else ""
    return dist / NAME / f"{NAME}{suffix}"


def launcher_entry(app: Path, icon: Path) -> str:
    """A freedesktop launcher (``.desktop``) for the built app on Linux."""
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=facehall\n"
        "Comment=Restore small faces in photos (AI-enhanced, a plausible reconstruction)\n"
        f'Exec="{app}"\n'
        f"Icon={icon}\n"
        "Terminal=false\n"
        "Categories=Graphics;Photography;\n"
    )


def run(command: Sequence[str | Path], *, cwd: Path, env: dict[str, str]) -> None:
    printed = " ".join(str(c) for c in command)
    print(f"$ {printed}", flush=True)
    subprocess.run([str(c) for c in command], cwd=cwd, env=env, check=True)


def sync() -> None:
    """The desktop environment from ``uv.lock``."""
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv was not found: https://docs.astral.sh/uv/")
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(ENV))
    env.pop("VIRTUAL_ENV", None)  # an activated environment of the project is not this one
    run([uv, "sync", "--locked", "--only-group", "desktop"], cwd=ROOT, env=env)


def source_env() -> dict[str, str]:
    """The environment that runs facehall from ``src/`` in the desktop environment."""
    paths = [str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths))


def yunet(given: Path | None) -> Path:
    """The YuNet weights to build in, downloaded (pinned sha256) when missing."""
    if given is not None:
        if not given.is_file():
            raise SystemExit(f"{given}: no such file")
        return given
    root = Path(os.environ.get("FACEHALL_WEIGHTS", "/mnt/storage/AI/Face/weights"))
    found = root / "yunet" / YUNET_FILE
    if found.is_file():
        return found
    root = WORK / "weights"
    env = dict(source_env(), FACEHALL_WEIGHTS=str(root))
    run([env_python(), ROOT / "scripts" / "download_weights.py", "yunet"], cwd=ROOT, env=env)
    return root / "yunet" / YUNET_FILE


def build(weights: Path) -> Path:
    """PyInstaller: the app folder (and on macOS the .app bundle)."""
    env = dict(source_env(), FACEHALL_DESKTOP_YUNET=str(weights))
    command: list[str | Path] = [env_python(), "-m", "PyInstaller", SPEC, "--noconfirm"]
    run([*command, "--clean", "--distpath", DIST, "--workpath", WORK], cwd=ROOT, env=env)
    app = executable()
    if sys.platform.startswith("linux"):
        entry = DIST / NAME / f"{NAME}.desktop"
        icon = DIST / NAME / "_internal" / "icon.png"
        entry.write_text(launcher_entry(app, icon if icon.is_file() else app), encoding="utf-8")
    return app


def check(app: Path) -> int:
    """The built app's ``--self-check``; on Linux without showing the window."""
    env = dict(os.environ)
    if sys.platform.startswith("linux"):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    print(f"$ {app} --self-check", flush=True)
    return subprocess.run([str(app), "--self-check"], env=env, check=False).returncode


def size(folder: Path) -> int:
    """Bytes in ``folder``; links (PyInstaller's on Linux) not counted twice."""
    return sum(p.lstat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="run the app from src/, without a build")
    mode.add_argument("--check", action="store_true", help="build, then run --self-check")
    parser.add_argument("--no-sync", action="store_true", help="keep .venv-desktop as it is")
    parser.add_argument("--yunet", type=Path, help="the YuNet weights to build in")
    parser.add_argument("app_args", nargs="*", help="with --run: arguments of the app")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.no_sync:
        sync()
    if args.run:
        command = [str(env_python()), "-m", "facehall.desktop", *args.app_args]
        return subprocess.run(command, cwd=ROOT, env=source_env(), check=False).returncode
    app = build(yunet(args.yunet))
    print(f"built {app} ({size(app.parent) / 1e6:.0f} MB in {app.parent})")
    if sys.platform == "darwin":
        print(f"and {DIST / 'facehall.app'}")
    return check(app) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
