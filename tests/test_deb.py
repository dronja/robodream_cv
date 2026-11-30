"""The Debian package of the desktop app (D46): its parts, without Docker or a real build."""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from facehall import desktop

OBJDUMP_P = """
Dynamic Section:
  NEEDED               libQt6Core.so.6
  NEEDED               libGL.so.1
  NEEDED               libc.so.6
  SONAME               libQt6Gui.so.6
"""
OBJDUMP_T = """
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.34) pthread_create
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.4)  memcpy
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.39  pidfd_getpid
"""
LDCONFIG = """\
1234 libs found in cache `/etc/ld.so.cache'
\tlibGL.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libGL.so.1
\tlibGL.so.1 (libc6) => /lib/i386-linux-gnu/libGL.so.1
\tlibc.so.6 (libc6,x86-64, OS ABI: Linux 3.2.0) => /lib/x86_64-linux-gnu/libc.so.6
"""


@pytest.fixture
def deb(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("build_deb")


def test_the_package_version_grows_with_the_commit_date(deb: ModuleType) -> None:
    assert deb.package_version("0.1.0", "20261130", "741f787", False) == "0.1.0+git20261130.741f787"
    assert deb.package_version("0.1.0", "20261130", "741f787", True).endswith(".dirty")
    if shutil.which("dpkg") is not None:
        older, newer = "0.1.0+git20261129.fffffff", "0.1.0+git20261130.0000000"
        assert subprocess.run(["dpkg", "--compare-versions", newer, "gt", older]).returncode == 0


def test_the_menu_entry_matches_the_apps_own_launcher(deb: ModuleType, tmp_path: Path) -> None:
    assert deb.NAME == desktop.LAUNCHER  # the user's --install-launcher replaces it
    lines = deb.desktop_entry().splitlines()
    assert "Exec=/opt/facehall-desktop/facehall-desktop" in lines
    assert f"Icon={desktop.LAUNCHER}" in lines and f"StartupWMClass={desktop.LAUNCHER}" in lines
    validate = shutil.which("desktop-file-validate")
    if validate is not None:
        entry = tmp_path / "facehall-desktop.desktop"
        entry.write_text(deb.desktop_entry())
        result = subprocess.run([validate, str(entry)], capture_output=True, text=True)
        assert result.returncode == 0 and not result.stdout.strip(), result.stdout


def test_the_control_file(deb: ModuleType) -> None:
    text = deb.control("0.1.0+git1.a", ["libc6 (>= 2.39)", "libgl1"], 750000, "A <a@b.c>")
    fields = dict(line.split(": ", 1) for line in text.splitlines() if not line.startswith(" "))
    assert fields["Depends"] == "libc6 (>= 2.39), libgl1"
    assert fields["Installed-Size"] == "750000" and fields["Architecture"] == "amd64"
    long = [line for line in text.splitlines() if line.startswith(" ")]
    assert long and all(len(line) <= 80 for line in long)
    assert " ." in long and any("plausible reconstruction" in line for line in long)


def test_the_models_must_be_the_reference_ones(deb: ModuleType, tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    for name in deb.MODELS:
        (models / name).write_bytes(name.encode())
    listed = tmp_path / "models.sha256"
    digests = {name: deb.sha256(models / name) for name in deb.MODELS}
    listed.write_text("".join(f"{d}  models/{n}\n" for n, d in digests.items()))
    assert deb.check_models(models, listed) == digests
    (models / "x8.onnx").write_bytes(b"another model")
    with pytest.raises(SystemExit, match="not the reference model"):
        deb.check_models(models, listed)
    (models / "x8.onnx").unlink()
    with pytest.raises(SystemExit, match="no such model"):
        deb.check_models(models, listed)


def test_the_system_dependencies_are_read_from_objdump_and_ldconfig(deb: ModuleType) -> None:
    assert deb.needed(OBJDUMP_P) == {"libQt6Core.so.6", "libGL.so.1", "libc.so.6"}
    assert max(deb.glibc_versions(OBJDUMP_T)) == (2, 39)
    assert (2, 4) in deb.glibc_versions(OBJDUMP_T)
    assert deb.library_paths(LDCONFIG) == {
        "libGL.so.1": "/lib/x86_64-linux-gnu/libGL.so.1",
        "libc.so.6": "/lib/x86_64-linux-gnu/libc.so.6",
    }


def fake_app(folder: Path) -> Path:
    app = folder / "facehall-desktop"
    (app / "_internal").mkdir(parents=True)
    program = app / "facehall-desktop"
    program.write_bytes(b"#!/bin/sh\n")
    program.chmod(0o775)
    (app / "_internal" / "libx.so.1").write_bytes(b"lib" * 100)
    (app / "_internal" / "libx.so").symlink_to("libx.so.1")
    (app / "_internal" / "data.txt").write_text("data")
    (app / "_internal" / "data.txt").chmod(0o664)
    return app


def test_the_package_tree(deb: ModuleType, tmp_path: Path) -> None:
    app = fake_app(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    for name in deb.MODELS:
        (models / name).write_bytes(name.encode())
    doc = tmp_path / "NOTES.md"
    doc.write_text("notes")
    icon = tmp_path / "icon.png"
    icon.write_bytes(b"png")
    root = deb.tree(
        app,
        models,
        [doc],
        icon,
        tmp_path / "deb",
        version="0.1.0+git20261130.741f787",
        commit="741f787",
        depends=["libc6 (>= 2.39)"],
        maintainer="A <a@b.c>",
        checksums={"x4.onnx": "1" * 64, "x8.onnx": "2" * 64},
    )
    opt = root / "opt/facehall-desktop"
    assert (opt / "models/x8.onnx").read_bytes() == b"x8.onnx"
    assert (opt / "_internal/libx.so").is_symlink()
    assert (root / "usr/bin/facehall-desktop").readlink() == Path(
        "/opt/facehall-desktop/facehall-desktop"
    )
    assert (opt / "facehall-desktop").stat().st_mode & 0o777 == 0o755
    assert (opt / "_internal/data.txt").stat().st_mode & 0o777 == 0o644
    share = root / "usr/share"
    assert (share / "icons/hicolor/512x512/apps/facehall-desktop.png").read_bytes() == b"png"
    assert "non-commercial research only" in (share / "doc/facehall-desktop/copyright").read_text()
    assert (share / "doc/facehall-desktop/NOTES.md").is_file()
    assert (
        "/opt/facehall-desktop/models/x4.onnx"
        in (share / "doc/facehall-desktop/models.sha256").read_text()
    )
    sums = (root / "DEBIAN/md5sums").read_text()
    assert "opt/facehall-desktop/models/x4.onnx" in sums and "DEBIAN" not in sums
    assert "libx.so\n" not in sums  # a link is not a file of its own
    control = (root / "DEBIAN/control").read_text()
    assert f"Installed-Size: {deb.installed_size(root)}" in control

    if shutil.which("dpkg-deb") is None:
        pytest.skip("dpkg-deb is not installed")
    built = deb.build_package(root, tmp_path / "out")
    assert built.name == "facehall-desktop_0.1.0+git20261130.741f787_amd64.deb"
    listing = subprocess.run(
        ["dpkg-deb", "-c", str(built)], capture_output=True, text=True, check=True
    ).stdout
    assert "root/root" in listing and "user" not in listing.split("\n")[0]
    assert "./usr/bin/facehall-desktop -> /opt/facehall-desktop/facehall-desktop" in listing
    field = subprocess.run(
        ["dpkg-deb", "-f", str(built), "Depends"], capture_output=True, text=True, check=True
    )
    assert field.stdout.strip() == "libc6 (>= 2.39)"


# --- the models next to the built app -----------------------------------------------------


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The app as the package installs it; returns its models folder."""
    for name in ("FACEHALL_MODELS", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    app = tmp_path / "opt" / "facehall-desktop"
    (app / "_internal").mkdir(parents=True)
    (app / "models").mkdir()
    (app / "facehall-desktop").write_bytes(b"elf")
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys._MEIPASS", str(app / "_internal"), raising=False)
    monkeypatch.setattr("sys.executable", str(app / "facehall-desktop"))
    return app / "models"


def test_the_users_models_come_before_the_apps(installed: Path, tmp_path: Path) -> None:
    user = tmp_path / "home/.local/share/facehall/models"
    assert desktop.app_models_dir() == installed
    assert desktop.model_path(4) == user / "x4.onnx"  # none anywhere: the user's folder
    (installed / "x4.onnx").write_bytes(b"app")
    assert desktop.model_path(4) == installed / "x4.onnx"
    user.mkdir(parents=True)
    (user / "x4.onnx").write_bytes(b"user")
    assert desktop.model_path(4) == user / "x4.onnx"
    assert desktop.model_path(8) == user / "x8.onnx"
    assert f"models.onnx_x4={user / 'x4.onnx'}" in desktop.overrides()


def test_the_app_is_found_through_a_link(
    installed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "bin" / "facehall-desktop"
    link.parent.mkdir()
    link.symlink_to(installed.parent / "facehall-desktop")
    monkeypatch.setattr("sys.executable", str(link))  # started as /usr/bin/facehall-desktop
    assert desktop.app_models_dir() == installed.resolve()


def test_running_from_the_source_has_no_models_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.frozen", False, raising=False)
    assert desktop.app_models_dir() is None
