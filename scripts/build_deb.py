"""Build the desktop app's Debian package (D46): the app, its models and a menu entry.

The app is built in a container of Ubuntu 24.04 (``desktop/Dockerfile.deb``), because the
system libraries PyInstaller copies set the oldest glibc it runs with; from there the package
installs on Ubuntu 24.04 and newer and on Debian 13. Only the standard library, ``git`` and
Docker are needed here:

    uv run --no-project scripts/build_deb.py                       # dist/facehall-desktop_*.deb
    uv run --no-project scripts/build_deb.py --test ubuntu:24.04 debian:13 ubuntu:26.04

Steps:

1. Build the image of ``desktop/Dockerfile.deb`` (Ubuntu 24.04, the libraries of the window).
2. In a container of it, as this user, with the sources mounted read only and the uv cache of
   this machine: copy the sources, ``scripts/build_desktop.py --check`` (the app and its
   self-check with the models), then ``--inside``: the package, with the dependencies the app
   leaves to the system, found with ``objdump`` and ``dpkg -S`` there.
3. ``--test``: install the package with apt in a fresh container of each image and run the
   app's ``--self-check`` there.

The package installs:

- ``/opt/facehall-desktop/``: the app, and the models in ``models/`` (``x4.onnx``,
  ``x8.onnx``, checked against ``docs/models.sha256``); a model in the user's models folder
  replaces the package's;
- ``/usr/bin/facehall-desktop``, the menu entry and the icon;
- ``/usr/share/doc/facehall-desktop/``: the copyright notice, the third-party licenses, the
  model card and the models' checksums.

Local builds only (D13): the package holds the trained weights (non-commercial research only)
and is meant for the owner's own machines, not for publishing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
NAME = "facehall-desktop"
PREFIX = Path("/opt") / NAME
DOCKERFILE = ROOT / "desktop" / "Dockerfile.deb"
IMAGE = "facehall-desktop-deb:ubuntu24.04"
YUNET_FILE = "face_detection_yunet_2026may.onnx"  # facehall.weights.YUNET_FILE
MODELS = ("x4.onnx", "x8.onnx")
# Copied into the container: what the build and the package need, not the environments,
# outputs, runs or data of this checkout.
SKIPPED = {
    *(".git", ".venv", ".venv-desktop", "build", "dist", "runs", "outputs", "models", "data"),
    *(".mypy_cache", ".pytest_cache", ".ruff_cache"),
}
WEIGHTS = Path("/weights") / YUNET_FILE  # where the container sees YuNet

DESCRIPTION = """\
Restore small faces in photos (facehall desktop app)
 facehall restores small, low-resolution faces in photos with a super-resolution
 model (x4 and x8), in a window of its own. Photos only; the models run on the
 CPU.
 .
 AI-enhanced: the restored faces are a plausible reconstruction, not a recovery
 of the real ones. Do not use them to identify a person or as evidence. Every
 output is marked as AI-enhanced.
 .
 The models were trained on CelebA and are for non-commercial research only."""


# --- the package --------------------------------------------------------------------------


def package_version(version: str, date: str, commit: str, dirty: bool) -> str:
    """A Debian version that grows with the commit date: ``0.1.0+git20261130.741f787``."""
    found = f"{version}+git{date}.{commit}"
    return f"{found}.dirty" if dirty else found


def desktop_entry() -> str:
    """The menu entry of the installed app (the same file name and window class as the app's
    own ``--install-launcher``, so that one replaces the other)."""
    program = PREFIX / NAME
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Version=1.5\n"
        "Name=facehall\n"
        "Comment=Restore small faces in photos (AI-enhanced: a plausible reconstruction)\n"
        f"TryExec={program}\n"
        f"Exec={program}\n"
        f"Icon={NAME}\n"
        "Terminal=false\n"
        "Categories=Graphics;Photography;\n"
        f"StartupWMClass={NAME}\n"
    )


def control(version: str, depends: Sequence[str], installed_kib: int, maintainer: str) -> str:
    return (
        f"Package: {NAME}\n"
        f"Version: {version}\n"
        "Architecture: amd64\n"
        f"Maintainer: {maintainer}\n"
        f"Installed-Size: {installed_kib}\n"
        f"Depends: {', '.join(depends)}\n"
        "Section: graphics\n"
        "Priority: optional\n"
        "Homepage: https://github.com/dronja/robodream_cv\n"
        f"Description: {DESCRIPTION}\n"
    )


def copyright_notice(commit: str) -> str:
    return f"""\
facehall desktop app
Source: https://github.com/dronja/robodream_cv (commit {commit})

facehall is licensed under the Apache License 2.0: /usr/share/common-licenses/Apache-2.0.

The app bundles third-party software under its own licenses: Python, Qt and Qt WebEngine
(LGPL-3.0, with Chromium and its third-party licenses), pywebview, ONNX Runtime, OpenCV, the
YuNet face detector (MIT) and system libraries of Ubuntu 24.04. See THIRD_PARTY_LICENSES.md in
this folder; the Qt libraries are separate files in /opt/{NAME}/_internal.

The restoration models (/opt/{NAME}/models) were trained on CelebA and are for
non-commercial research only; see MODEL_CARD.md. This package is for local use on the owner's
own machines and is not published.

The restored faces are a plausible reconstruction, not a recovery of the real ones. Do not use
them to identify a person or as evidence.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_models(models: Path, listed: Path) -> dict[str, str]:
    """The models' sha256; those named in ``docs/models.sha256`` must match it."""
    expected = {}
    if listed.is_file():
        for line in listed.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                expected[Path(parts[1]).name] = parts[0]
    found = {}
    for name in MODELS:
        path = models / name
        if not path.is_file():
            raise SystemExit(f"{path}: no such model (facehall export onnx, docs/USAGE.md §3.3)")
        found[name] = sha256(path)
        if name in expected and expected[name] != found[name]:
            raise SystemExit(f"{path}: not the reference model of {listed.name}")
    return found


def normalize_modes(root: Path) -> None:
    """Folders and programs 0755, other files 0644; links as they are."""
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        if path.is_dir() or path.stat().st_mode & 0o111:
            path.chmod(0o755)
        else:
            path.chmod(0o644)


def installed_size(root: Path) -> int:
    """KiB, as ``Installed-Size`` counts them: the installed files (not ``DEBIAN``), links
    not counted twice."""
    total = sum(
        p.lstat().st_size
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink() and "DEBIAN" not in p.relative_to(root).parts
    )
    return (total + 1023) // 1024


def md5sums(root: Path) -> str:
    lines = []
    for path in sorted(root.rglob("*")):
        if (
            path.is_file()
            and not path.is_symlink()
            and "DEBIAN" not in path.relative_to(root).parts
        ):
            digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
            lines.append(f"{digest}  {path.relative_to(root).as_posix()}")
    return "\n".join(lines) + "\n"


def tree(
    app: Path,
    models: Path,
    docs: Iterable[Path],
    icon: Path,
    target: Path,
    *,
    version: str,
    commit: str,
    depends: Sequence[str],
    maintainer: str,
    checksums: dict[str, str],
) -> Path:
    """The package's file tree in ``target``."""
    if target.exists():
        shutil.rmtree(target)
    opt = target / PREFIX.relative_to("/")
    shutil.copytree(app, opt, symlinks=True)
    (opt / "models").mkdir()
    for name in MODELS:
        shutil.copyfile(models / name, opt / "models" / name)
    share = target / "usr" / "share"
    (target / "usr" / "bin").mkdir(parents=True)
    (target / "usr" / "bin" / NAME).symlink_to(PREFIX / NAME)
    (share / "applications").mkdir(parents=True)
    (share / "applications" / f"{NAME}.desktop").write_text(desktop_entry(), encoding="utf-8")
    icons = share / "icons" / "hicolor" / "512x512" / "apps"
    icons.mkdir(parents=True)
    shutil.copyfile(icon, icons / f"{NAME}.png")
    doc = share / "doc" / NAME
    doc.mkdir(parents=True)
    (doc / "copyright").write_text(copyright_notice(commit), encoding="utf-8")
    for path in docs:
        shutil.copyfile(path, doc / path.name)
    (doc / "models.sha256").write_text(
        "".join(f"{digest}  {PREFIX}/models/{name}\n" for name, digest in checksums.items())
    )
    normalize_modes(target)
    meta = target / "DEBIAN"
    meta.mkdir()
    (meta / "md5sums").write_text(md5sums(target))
    (meta / "control").write_text(control(version, depends, installed_size(target), maintainer))
    normalize_modes(meta)
    return target


def build_package(root: Path, out: Path) -> Path:
    """``dpkg-deb`` with root as the owner and xz, which every target's dpkg reads."""
    fields = dict(
        line.split(": ", 1)
        for line in (root / "DEBIAN" / "control").read_text().splitlines()
        if ": " in line and not line.startswith(" ")
    )
    deb = out / f"{fields['Package']}_{fields['Version']}_{fields['Architecture']}.deb"
    out.mkdir(parents=True, exist_ok=True)
    command = ["dpkg-deb", "--root-owner-group", "-Zxz", "--build", str(root), str(deb)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return deb


# --- what the app leaves to the system ------------------------------------------------------


def elf_files(folder: Path) -> list[Path]:
    found = []
    for path in folder.rglob("*"):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as file:
                if file.read(4) == b"\x7fELF":
                    found.append(path)
    return found


def needed(objdump_private: str) -> set[str]:
    """The ``NEEDED`` libraries in ``objdump -p`` output."""
    return set(re.findall(r"^\s*NEEDED\s+(\S+)$", objdump_private, flags=re.M))


def glibc_versions(objdump_dynamic: str) -> set[tuple[int, ...]]:
    """The ``GLIBC_x.y`` symbol versions in ``objdump -T`` output."""
    return {
        tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_(\d+(?:\.\d+)+)", objdump_dynamic)
    }


def library_paths(ldconfig: str) -> dict[str, str]:
    """soname → path from ``ldconfig -p`` (the x86-64 entries)."""
    found: dict[str, str] = {}
    for name, flags, path in re.findall(r"^\s*(\S+) \(([^)]*)\) => (\S+)$", ldconfig, flags=re.M):
        if "x86-64" in flags:
            found.setdefault(name, path)
    return found


def owner(path: str) -> str | None:
    """The package that installed ``path`` (``dpkg -S``), with and without the merged /usr."""
    candidates = [path]
    if path.startswith("/lib"):
        candidates.append("/usr" + path)
    elif path.startswith("/usr/lib"):
        candidates.append(path.removeprefix("/usr"))
    for candidate in candidates:
        result = subprocess.run(["dpkg", "-S", candidate], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.split(":", 1)[0].strip()
    return None


def depends(app: Path) -> tuple[list[str], list[str]]:
    """The packages the app needs from the system: libc6 at the newest glibc version any of
    its files asks for, and the owners of the libraries it needs but does not carry. Also
    returns the libraries that nothing here provides."""
    files = elf_files(app)
    carried = {p.name for p in app.rglob("*")}
    wanted: set[str] = set()
    versions: set[tuple[int, ...]] = set()
    for path in files:
        wanted |= needed(
            subprocess.run(["objdump", "-p", str(path)], capture_output=True, text=True).stdout
        )
        versions |= glibc_versions(
            subprocess.run(["objdump", "-T", str(path)], capture_output=True, text=True).stdout
        )
    paths = library_paths(subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout)
    packages: set[str] = set()
    missing = []
    for soname in sorted(wanted - carried):
        found = owner(paths[soname]) if soname in paths else None
        if found is None:
            missing.append(soname)
        elif found != "libc6":
            packages.add(found)
    glibc = ".".join(map(str, max(versions))) if versions else "2.17"
    return [f"libc6 (>= {glibc})", *sorted(packages)], missing


# --- the steps ----------------------------------------------------------------------------


def run(
    command: Sequence[str | Path], *, cwd: Path | None = None, env: dict[str, str] | None = None
) -> None:
    print("$ " + " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], cwd=cwd, env=env, check=True)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def facehall_version() -> str:
    text = (ROOT / "src" / "facehall" / "__init__.py").read_text()
    match = re.search(r'^__version__ = "([^"]+)"', text, flags=re.M)
    if match is None:
        raise SystemExit("no __version__ in src/facehall/__init__.py")
    return match.group(1)


def docker(*args: str | Path) -> list[str]:
    """A docker command; through ``sg docker`` when this shell is not in the group yet."""
    command = ["docker", *map(str, args)]
    if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
        return command
    return ["sg", "docker", "-c", " ".join(_quote(c) for c in command)]


def _quote(text: str) -> str:
    return text if re.fullmatch(r"[\w@%+=:,./-]+", text) else "'" + text.replace("'", "'\\''") + "'"


def outside(args: argparse.Namespace) -> Path:
    """Build the image, then the app and the package in a container of it."""
    version = package_version(
        facehall_version(),
        git("log", "-1", "--format=%cd", "--date=format:%Y%m%d"),
        git("rev-parse", "--short=7", "HEAD"),
        bool(git("status", "--porcelain", "--untracked-files=no")),
    )
    maintainer = f"{git('config', 'user.name')} <{git('config', 'user.email')}>"
    yunet = (
        args.yunet
        or Path(os.environ.get("FACEHALL_WEIGHTS", "/mnt/storage/AI/Face/weights"))
        / "yunet"
        / YUNET_FILE
    )
    models = args.models.resolve()
    check_models(models, ROOT / "docs" / "models.sha256")
    if not yunet.is_file():
        raise SystemExit(f"{yunet}: no YuNet weights (scripts/download_weights.py yunet, --yunet)")
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache" / "uv"))
    cache.mkdir(parents=True, exist_ok=True)
    run(docker("build", "-f", DOCKERFILE, "-t", IMAGE, DOCKERFILE.parent))
    # fmt: off
    inside = [
        "uv", "run", "--no-project", "--python", "3.12", "/repo/scripts/build_deb.py", "--inside",
        "--version", version, "--maintainer", maintainer, "--commit", git("rev-parse", "HEAD"),
    ]
    # fmt: on
    # fmt: off
    command = docker(
        "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "--shm-size", "1g",
        "-e", "HOME=/tmp/home", "-e", "UV_CACHE_DIR=/uv-cache",
        "-e", "QTWEBENGINE_DISABLE_SANDBOX=1",  # no user namespaces in the container
        "-v", f"{ROOT}:/repo:ro", "-v", f"{cache}:/uv-cache", "-v", f"{out}:/out",
        "-v", f"{models}:/models:ro", "-v", f"{yunet.resolve()}:{WEIGHTS}:ro",
        "-w", "/tmp", IMAGE, *inside,
    )
    # fmt: on
    run(command)
    return out / f"{NAME}_{version}_amd64.deb"


def inside(args: argparse.Namespace) -> Path:
    """In the container: copy the sources, build and check the app, make the package."""
    work = Path("/tmp/work")
    shutil.copytree("/repo", work, ignore=lambda folder, names: SKIPPED & set(names))
    env = dict(os.environ, FACEHALL_MODELS="/models")
    builder = [sys.executable, "scripts/build_desktop.py", "--check", "--yunet", str(WEIGHTS)]
    run(builder, cwd=work, env=env)
    app = work / "dist" / NAME
    found, missing = depends(app)
    print("Depends: " + ", ".join(found), flush=True)
    if missing:
        print("not on this system (their users would fail to load): " + ", ".join(missing))
    checksums = check_models(Path("/models"), work / "docs" / "models.sha256")
    root = tree(
        app,
        Path("/models"),
        [work / "docs" / "THIRD_PARTY_LICENSES.md", work / "docs" / "MODEL_CARD.md"],
        work / "desktop" / "icon.png",
        work / "deb",
        version=args.version,
        commit=args.commit,
        depends=found,
        maintainer=args.maintainer,
        checksums=checksums,
    )
    deb = build_package(root, Path("/out"))
    size = deb.stat().st_size / 1e6
    print(f"built {deb.name} ({size:.0f} MB, installs {installed_size(root) / 1024:.0f} MiB)")
    return deb


def test(deb: Path, images: Sequence[str]) -> int:
    """Install the package with apt in a fresh container of each image; run the self-check."""
    failed = []
    for image in images:
        script = (
            "set -e; apt-get update -qq; "
            f"apt-get install -y -qq --no-install-recommends /deb/{deb.name} >/dev/null; "
            "QT_QPA_PLATFORM=offscreen QTWEBENGINE_DISABLE_SANDBOX=1 facehall-desktop --self-check"
        )
        print(f"--- {image}", flush=True)
        # fmt: off
        command = docker(
            "run", "--rm", "--shm-size", "1g", "-e", "DEBIAN_FRONTEND=noninteractive",
            "-v", f"{deb.parent}:/deb:ro", image, "bash", "-c", script,
        )
        # fmt: on
        if subprocess.run(command, check=False).returncode != 0:
            failed.append(image)
    print("failed on: " + ", ".join(failed) if failed else f"passed on: {', '.join(images)}")
    return 1 if failed else 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="x4.onnx, x8.onnx")
    parser.add_argument("--yunet", type=Path, help="the YuNet weights to build in")
    parser.add_argument("--out", type=Path, default=DIST, help="where the package goes")
    parser.add_argument("--test", nargs="+", metavar="IMAGE", help="install and check in these")
    parser.add_argument("--deb", type=Path, help="with --test: an existing package, no build")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--version", help=argparse.SUPPRESS)
    parser.add_argument("--commit", help=argparse.SUPPRESS)
    parser.add_argument("--maintainer", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.inside:
        inside(args)
        return 0
    deb = args.deb.resolve() if args.deb else outside(args)
    return test(deb, args.test) if args.test else 0


if __name__ == "__main__":
    sys.exit(main())
