"""The desktop app (D45): its folders, config, server, self-check, packages and build script.

No window: pywebview is not in the development environment, and a window needs a display.
The window itself was checked by hand and with ``--self-check`` (docs/PROJECT.md §9).
"""

import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from facehall import desktop
from facehall.config import load_config
from facehall.pipeline import Enhancer, PipelineConfig, UiConfig
from facehall.ui import Batches, Settings, create_app, prepare
from facehall.weights import YUNET_FILE

TOKEN = "d" * 32
HAS_WEBVIEW = importlib.util.find_spec("webview") is not None


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home folder of its own, without the app's environment variables."""
    for name in ("FACEHALL_MODELS", "FACEHALL_WEIGHTS", "XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path


# --- folders and config ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("platform", "variable", "expected"),
    [
        ("linux", None, ".local/share/facehall"),
        ("linux", "XDG_DATA_HOME", "xdg/facehall"),
        ("darwin", None, "Library/Application Support/facehall"),
        ("win32", None, "AppData/Local/facehall"),
        ("win32", "LOCALAPPDATA", "xdg/facehall"),
    ],
)
def test_the_data_folder_of_each_platform(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    variable: str | None,
    expected: str,
) -> None:
    monkeypatch.setattr("sys.platform", platform)
    if variable is not None:
        monkeypatch.setenv(variable, str(home / "xdg"))
    assert desktop.data_dir() == home / expected
    assert desktop.models_dir() == home / expected / "models"
    monkeypatch.setenv("FACEHALL_MODELS", "~/models")
    assert desktop.models_dir() == home / "models"


def test_the_config_takes_onnx_models_from_the_models_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("facehall.weights.DEFAULT_ROOT", str(home / "no-weights"))
    folder = home / ".local/share/facehall/models"
    config = load_config(desktop.DEFAULT_PIPELINE, PipelineConfig, desktop.overrides())
    assert config.models.backend == "onnx"
    assert Path(config.models.path(4)) == folder / "x4.onnx"
    assert Path(config.models.path(8)) == folder / "x8.onnx"
    assert Path(config.detector.weights) == folder / YUNET_FILE  # nothing found: named there


def test_the_detector_weights_are_found(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("facehall.weights.DEFAULT_ROOT", str(home / "no-weights"))
    bundle = home / "bundle"
    (bundle / "weights").mkdir(parents=True)
    (bundle / "weights" / YUNET_FILE).write_bytes(b"onnx")
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys._MEIPASS", str(bundle), raising=False)
    assert desktop.bundle_dir() == bundle
    assert desktop.default_pipeline() == bundle / "configs/pipeline/default.yaml"
    assert desktop.detector_weights() == bundle / "weights" / YUNET_FILE
    monkeypatch.setenv("FACEHALL_WEIGHTS", str(home / "weights"))
    assert desktop.detector_weights() is None  # the variable wins: facehall.weights' default
    assert not any(o.startswith("detector.") for o in desktop.overrides())


@pytest.mark.parametrize(
    ("lang", "expected"), [("uk_UA.UTF-8", "uk"), ("en_US.UTF-8", "en"), ("C", "en")]
)
def test_the_language_of_the_native_dialogs(
    monkeypatch: pytest.MonkeyPatch, lang: str, expected: str
) -> None:
    for name in ("LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANG", lang)
    monkeypatch.setattr("locale.getlocale", lambda: (None, None))
    assert desktop.language() == expected
    assert set(desktop.TEXTS[expected]) == set(desktop.TEXTS["en"])


def test_the_photo_filter_matches_both_cases() -> None:
    text = desktop.photo_filter("Фото")
    assert text.startswith("Фото (") and text.endswith(")")
    patterns = text[len("Фото (") : -1].split(";")
    assert {"*.jpg", "*.JPG", "*.tiff", "*.TIFF", "*.webp"} <= set(patterns)


# --- the Linux launcher --------------------------------------------------------------------


@pytest.fixture
def built(home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A built app on Linux: its folder, bundle and executable; returns the executable."""
    folder = home / "apps" / "my facehall"
    bundle = folder / "_internal"
    bundle.mkdir(parents=True)
    (bundle / "icon.png").write_bytes(b"png")
    executable = folder / "facehall-desktop"
    executable.write_bytes(b"elf")
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys._MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr("sys.executable", str(executable))
    monkeypatch.setattr(desktop, "setup_logging", lambda: None)
    return executable


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/opt/facehall/facehall-desktop", '"/opt/facehall/facehall-desktop"'),
        ("/home/a b/x", '"/home/a b/x"'),
        # quoting escapes " ` $ \ with a backslash; the string value then doubles backslashes
        ('/p/a"b`c$d\\e/x', '"/p/a\\\\"b\\\\`c\\\\$d\\\\\\\\e/x"'),
        ("/p/100%/x", '"/p/100%%/x"'),
    ],
)
def test_the_launcher_quotes_its_program(path: str, expected: str) -> None:
    assert desktop.exec_value(Path(path)) == expected


def test_the_launcher_refuses_a_path_with_a_line_break() -> None:
    with pytest.raises(ValueError, match="line breaks"):
        desktop.exec_value(Path("/p/a\nb/x"))


def test_the_launcher_is_a_valid_desktop_entry(tmp_path: Path) -> None:
    validate = shutil.which("desktop-file-validate")
    if validate is None:
        pytest.skip("desktop-file-validate is not installed")
    entry = tmp_path / "facehall-desktop.desktop"
    entry.write_text(desktop.launcher_entry(Path('/opt/my "apps"/$x/facehall-desktop')))
    result = subprocess.run([validate, str(entry)], capture_output=True, text=True, check=False)
    assert result.returncode == 0 and not result.stdout.strip(), result.stdout


def test_the_built_app_installs_and_removes_its_launcher(
    built: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = home / "data/applications/facehall-desktop.desktop"
    icon = home / "data/icons/hicolor/512x512/apps/facehall-desktop.png"
    assert desktop.launcher_files() == (entry, icon)
    assert desktop.main(["--install-launcher"]) == 0
    lines = entry.read_text().splitlines()
    assert lines[0] == "[Desktop Entry]"
    assert f'Exec="{built}"' in lines and f"TryExec={built}" in lines
    assert "Icon=facehall-desktop" in lines and "StartupWMClass=facehall-desktop" in lines
    assert icon.read_bytes() == b"png"
    assert f"written: {entry}" in capsys.readouterr().out
    assert desktop.main(["--install-launcher"]) == 0  # again, e.g. after moving the folder
    assert desktop.main(["--remove-launcher"]) == 0
    assert not entry.exists() and not icon.exists()
    assert desktop.main(["--remove-launcher"]) == 0
    assert "no launcher to remove" in capsys.readouterr().out


def test_only_the_built_app_on_linux_writes_a_launcher(
    built: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("sys.platform", "darwin")
    with pytest.raises(RuntimeError, match="facehall.app"):
        desktop.install_launcher()
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("sys.frozen", False)
    assert desktop.main(["--install-launcher"]) == 2
    assert "only the built app" in caplog.text
    assert not desktop.launcher_files()[0].exists()


def test_the_window_icon(built: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert desktop.app_icon() == built.parent / "_internal" / "icon.png"
    monkeypatch.setattr("sys.frozen", False)
    monkeypatch.chdir(Path(__file__).parents[1])
    assert desktop.app_icon() == Path("desktop/icon.png")  # running from the source


# --- the server and the self-check ---------------------------------------------------------


class FakeRestorer:
    """Nearest-neighbour upscaling, with the model's sizes."""

    def __init__(self, scale: int = 4) -> None:
        self.scale, self.hr_size, self.lr_size = scale, 128, 128 // scale
        self.device = "cpu"
        self.info: dict[str, Any] = {"name": f"fake-x{scale}", "scale": scale, "sha256": "0" * 64}

    def __call__(self, lr: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        out: npt.NDArray[np.float32] = lr.repeat(self.scale, axis=2).repeat(self.scale, axis=3)
        return out


class NoFaces:
    def detect(self, image: npt.NDArray[np.uint8]) -> list[Any]:
        return []


def fake_enhancer(scale: int) -> Enhancer:
    return Enhancer(FakeRestorer(scale), PipelineConfig(), detector=NoFaces())


def settings(folder: Path, *, desktop_mode: bool = True) -> Settings:
    return Settings(
        home=folder,
        output=folder / "out",
        scales={4: True, 8: False},
        backend="onnx",
        device="cpu",
        ffmpeg=False,
        videos=not desktop_mode,
        desktop=desktop_mode,
        models_folder=folder / "models",
    )


@pytest.fixture
def served(tmp_path: Path) -> Iterator[Callable[[bool], str]]:
    """Serve the page in a thread as the app does; returns its address."""
    servers: list[Any] = []

    def start(desktop_mode: bool) -> str:
        app = create_app(
            Batches(fake_enhancer),
            settings(tmp_path, desktop_mode=desktop_mode),
            UiConfig(),
            token=TOKEN,
        )
        sock = desktop.bind("127.0.0.1", 0)
        server, thread = desktop.serve(app, sock)
        servers.append((server, thread))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(10)


def test_a_taken_port_gives_a_free_one() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        sock = desktop.bind("127.0.0.1", port)
        try:
            assert sock.getsockname()[1] not in (0, port)
        finally:
            sock.close()


def test_the_page_check_in_a_served_app(served: Callable[[bool], str]) -> None:
    base = served(True)
    assert desktop.check_page(base, TOKEN) == []
    assert desktop.check_page(base, "w" * 32) != []  # the token is checked
    assert desktop.check_page(served(False), TOKEN) == ["/api/info: not the desktop mode"]


def test_the_model_check(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert desktop.check_models(Batches(fake_enhancer), settings(tmp_path)) == []
    assert "no x8 model" in caplog.text

    def broken(scale: int) -> Enhancer:
        raise FileNotFoundError("x4.onnx: no model")

    problems = desktop.check_models(Batches(broken), settings(tmp_path))
    assert problems == ["x4: FileNotFoundError: x4.onnx: no model"]


def test_the_app_uses_the_onnx_model_of_its_models_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch, onnx_x4: Path
) -> None:
    """The app's config, its batches and its self-check of a real (tiny) ONNX model."""
    monkeypatch.setenv("FACEHALL_MODELS", str(onnx_x4.parent))
    config = load_config(desktop.DEFAULT_PIPELINE, PipelineConfig, desktop.overrides())
    batches, found = prepare(config, desktop.DEFAULT_PIPELINE, "cpu", videos=False, desktop=True)
    try:
        assert found.scales == {4: True, 8: False} and found.models_folder == onnx_x4.parent
        assert (found.videos, found.desktop, found.backend) == (False, True, "onnx")
        enhancer = batches.load(4)
        enhancer._detector = NoFaces()  # the YuNet weights are not part of the tests
        monkeypatch.setattr(batches, "load", lambda scale: enhancer)
        assert desktop.check_models(batches, found) == []
    finally:
        batches.close()


@pytest.mark.skipif(HAS_WEBVIEW, reason="pywebview is installed here")
def test_without_pywebview_the_app_says_how_to_run_it(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(desktop, "setup_logging", lambda: None)  # keeps caplog's handler
    assert desktop.main([]) == 2
    assert "scripts/build_desktop.py --run" in caplog.text


def test_the_version() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "facehall.desktop", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.startswith("facehall ")


# --- the packages --------------------------------------------------------------------------


def requirement_name(text: str) -> str:
    for separator in "<>=!~;[ ":
        text = text.split(separator)[0]
    return text.lower()


def desktop_group() -> tuple[list[str], list[str]]:
    """The package's runtime dependencies and the desktop group's packages."""
    project = tomllib.loads(Path("pyproject.toml").read_text())
    groups = project["dependency-groups"]

    def resolve(name: str) -> list[str]:
        out: list[str] = []
        for item in groups[name]:
            out += resolve(item["include-group"]) if isinstance(item, dict) else [item]
        return out

    return project["project"]["dependencies"], resolve("desktop")


def test_the_desktop_group_follows_the_package_dependencies() -> None:
    dependencies, group = desktop_group()
    bounds = {requirement_name(d): d for d in dependencies}
    own = {requirement_name(r) for r in group} - set(bounds)
    assert own == {"pywebview", "qtpy", "pyside6", "pyinstaller"}
    for requirement in group:
        if requirement_name(requirement) in bounds:
            assert bounds[requirement_name(requirement)] == requirement


DESKTOP_WITH_ITS_PACKAGES = """
import importlib.abc, json, sys
from pathlib import Path

BLOCKED = set(json.loads(sys.argv[1]))

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{name} is not in the desktop app")
        return None

sys.meta_path.insert(0, Block())
from fastapi.testclient import TestClient
from facehall import desktop
from facehall.config import load_config
from facehall.pipeline import PipelineConfig
from facehall.ui import create_app, prepare

config = load_config(desktop.DEFAULT_PIPELINE, PipelineConfig, desktop.overrides())
batches, settings = prepare(config, desktop.DEFAULT_PIPELINE, "cpu", videos=False, desktop=True)
enhancer = batches.load(4)
class NoFaces:
    def detect(self, image):
        return []
enhancer._detector = NoFaces()
batches.load = lambda scale: enhancer
assert desktop.check_models(batches, settings) == []
app = create_app(batches, settings, config.ui, token="x" * 32)
with TestClient(app, base_url="http://127.0.0.1:8101") as client:
    info = client.get("/api/info", headers={"X-Facehall-Token": "x" * 32}).json()
assert info["desktop"] and not info["videos"], info
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
assert not loaded, loaded
"""


def test_the_app_runs_with_the_desktop_packages_only(home: Path, onnx_x4: Path) -> None:
    """The app imports none of the package's runtime dependencies that its group leaves out
    (PyTorch, the ONNX exporter, pyarrow, safetensors, …), which its build leaves out too."""
    dependencies, group = desktop_group()
    kept = {requirement_name(r) for r in group}
    blocked = sorted(
        requirement_name(d).replace("-", "_")
        for d in dependencies
        if requirement_name(d) not in kept
    )
    assert {"torch", "torchvision", "onnx", "onnxscript", "pyarrow", "safetensors"} <= set(blocked)
    spec = Path("desktop/facehall-desktop.spec").read_text()
    for name in ("torch", "torchvision", "onnx", "onnxscript", "pyarrow", "safetensors"):
        assert f'"{name}"' in spec, f"the build does not exclude {name}"
    environment = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "FACEHALL_MODELS": str(onnx_x4.parent),
        "PYTHONPATH": "src",
    }
    result = subprocess.run(
        [sys.executable, "-c", DESKTOP_WITH_ITS_PACKAGES, json.dumps(blocked)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]


# --- the build script ----------------------------------------------------------------------


@pytest.fixture
def build_script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("build_desktop")


def test_the_build_script_paths(build_script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_script.sys, "platform", "win32")
    assert build_script.env_python(Path("env")) == Path("env/Scripts/python.exe")
    assert build_script.executable(Path("dist")) == Path(
        "dist/facehall-desktop/facehall-desktop.exe"
    )
    monkeypatch.setattr(build_script.sys, "platform", "linux")
    assert build_script.env_python(Path("env")) == Path("env/bin/python")
    assert build_script.executable(Path("dist")) == Path("dist/facehall-desktop/facehall-desktop")
    assert build_script.YUNET_FILE == YUNET_FILE


def test_the_build_size_counts_links_once(build_script: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "lib.so").write_bytes(b"x" * 100)
    (tmp_path / "link.so").symlink_to(tmp_path / "lib.so")
    assert build_script.size(tmp_path) == 100


def test_the_build_script_arguments(build_script: ModuleType, tmp_path: Path) -> None:
    args = build_script.parse_args(["--run", "--no-sync", "--", "--debug", "--set", "a=b"])
    assert args.run and args.no_sync and args.app_args == ["--debug", "--set", "a=b"]
    with pytest.raises(SystemExit):
        build_script.parse_args(["--run", "--check"])
    with pytest.raises(SystemExit, match="no such file"):
        build_script.yunet(tmp_path / "missing.onnx")
