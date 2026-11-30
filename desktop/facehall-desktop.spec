# PyInstaller spec of the desktop app (D45). Run through scripts/build_desktop.py, which syncs
# the `desktop` dependency group into .venv-desktop and sets FACEHALL_DESKTOP_YUNET.
#
# One folder (not one file): it starts faster, and Qt's LGPL libraries stay separate files.
# What goes in: facehall from src/, the page (facehall/ui/static), the pipeline config, the YuNet
# face detector (MIT, D31) and the app icon. What stays out: the restoration models (D39: they
# live in the models folder of the user, facehall.desktop.models_dir), PyTorch and the training
# and export packages, which the app does not import (D34).

import os
import sys
from pathlib import Path

from PIL import Image
from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).parent  # SPECPATH, workpath, Analysis, …: PyInstaller's spec globals
NAME = "facehall-desktop"
WORK = Path(workpath)

# Icons in the platform's format, from the committed PNG.
png = ROOT / "desktop" / "icon.png"
icon = None
if sys.platform == "win32":
    icon = WORK / "facehall.ico"
    Image.open(png).save(icon, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
elif sys.platform == "darwin":
    icon = WORK / "facehall.icns"
    Image.open(png).save(icon)

datas = [
    (str(ROOT / "src" / "facehall" / "ui" / "static"), "facehall/ui/static"),
    (str(ROOT / "configs" / "pipeline" / "default.yaml"), "configs/pipeline"),
    (str(png), "."),
    *collect_data_files("webview"),
]
yunet = os.environ.get("FACEHALL_DESKTOP_YUNET")
if yunet:
    datas.append((yunet, "weights"))

excludes = [
    # never imported by the app; kept out in case an optional import pulls them in
    "torch", "torchvision", "torchmetrics", "onnx", "onnxscript", "pyarrow", "safetensors",
    "matplotlib", "tkinter", "IPython", "pytest",
    # pywebview's other backends on Linux; the app runs Qt there
    "gi", "cefpython3", "PyQt5", "PyQt6",
]

a = Analysis(
    [str(ROOT / "desktop" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    hiddenimports=[
        "uvicorn.loops.asyncio",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.lifespan.on",
        "webview.platforms.qt" if sys.platform.startswith("linux") else "webview",
    ],
    excludes=excludes,
    noarchive=False,
)

# Linux: PyInstaller's PySide6 hooks bring every QML plugin, and the Qt modules those need, but
# the window is a Qt WebEngine widget without QML. Dropping them, and the translations other
# than English and Ukrainian, roughly halves the folder; checked with --self-check and by hand.
# Windows and macOS keep PyInstaller's defaults (not built here, D45).
UNUSED_QT = (
    "Qt63D", "Quick3D", "QuickControls2", "QuickDialogs2", "QuickTemplates2", "QuickLayouts",
    "QuickShapes", "QuickParticles", "QuickEffects", "QuickTimeline", "QuickVectorImage",
    "QuickTest", "Labs", "Charts", "DataVisualization", "Graphs", "Pdf", "Multimedia",
    "Location", "SpatialAudio", "TextToSpeech", "VirtualKeyboard", "Scxml", "StateMachine",
    "ShaderTools", "Sensors", "RemoteObjects", "Bluetooth", "Nfc", "SerialPort", "Lottie",
    "WaylandCompositor",  # the server side of Wayland; nothing links it, it needs libwayland-server
    # plugins that need the modules above
    "libqpdf", "qtvirtualkeyboard", "qtposition_nmea",
)
LANGUAGES = ("en", "en-US", "en-GB", "uk")


def kept(entry):
    dest = entry[0].replace("\\", "/")
    name = dest.rsplit("/", 1)[-1]
    if "PySide6/Qt/qml/" in dest or "/plugins/qmltooling/" in dest:
        return False
    if any(part in name for part in UNUSED_QT):
        return False
    if "/qtwebengine_locales/" in dest:
        return name.split(".")[0] in LANGUAGES
    if "PySide6/Qt/translations/" in dest and name.endswith(".qm"):
        return name.rsplit("_", 1)[-1].removesuffix(".qm") in LANGUAGES
    return True


if sys.platform.startswith("linux"):
    a.binaries = [entry for entry in a.binaries if kept(entry)]
    a.datas = [entry for entry in a.datas if kept(entry)]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,
    icon=str(icon) if icon else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME)
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="facehall.app",
        icon=str(icon),
        bundle_identifier=None,  # a local build (D13): no identifier, no signing
        info_plist={"NSHighResolutionCapable": True},
    )
