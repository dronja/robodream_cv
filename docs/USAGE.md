# Using facehall

> A practical guide to facehall 0.1.0 and the `main` branch after it: installation, models,
> photos, videos, the web interface, the desktop app, the REST API, the Docker images,
> configuration and troubleshooting. Last updated: **2026-11-30**.
>
> - What the models are, how well they work and their limits: [`MODEL_CARD.md`](MODEL_CARD.md).
> - Training, evaluation and every command of the project: [`PROJECT.md`](PROJECT.md) §12.

**Before you start.** facehall restores **small faces**: about 8 px between the eyes (×4) or
4 px (×8). The output is a plausible reconstruction, not a recovery of the real face. Do not use
it to identify a person or as evidence; show it next to the original. Every output is marked as
AI-enhanced. Use is limited to non-commercial research (`MODEL_CARD.md` §2–3).

## Contents

1. [What you need](#1-what-you-need)
2. [Install](#2-install)
3. [Get the models](#3-get-the-models)
4. [Photos](#4-photos)
5. [Videos](#5-videos)
6. [The web interface](#6-the-web-interface)
7. [The desktop app](#7-the-desktop-app)
8. [Reading the marks](#8-reading-the-marks)
9. [The REST API](#9-the-rest-api)
10. [Docker](#10-docker)
11. [Configuration](#11-configuration)
12. [Troubleshooting](#12-troubleshooting)

## 1. What you need

| What | Needed for | Notes |
|---|---|---|
| Linux, x86-64 | everything | Developed and tested on Linux only |
| [uv](https://docs.astral.sh/uv/) | installing and running | uv installs Python 3.12 itself |
| The restoration models | restoring faces | Not published: see [§3](#3-get-the-models) |
| YuNet face detector (230 kB) | finding faces | Downloaded by a script, [§3.1](#31-the-face-detector) |
| NVIDIA GPU | optional | Faster restoration only (see [§4.6](#46-speed)). The PyTorch build needs a driver for CUDA 13.2 |
| `ffmpeg` | videos only | e.g. `sudo apt install ffmpeg` |
| Docker | the images only | plus the NVIDIA Container Toolkit for the GPU image |
| About 3 GB of disk | the desktop app only | its build environment (1.1 GB) and the built app (0.7 GB on Linux); no PyTorch ([§7](#7-the-desktop-app)) |

## 2. Install

```bash
git clone https://github.com/dronja/robodream_cv.git && cd robodream_cv
uv sync                      # with PyTorch for CUDA (Linux)
uv sync --extra cpu          # or: CPU-only PyTorch, much smaller; then `uv run --extra cpu ...`
uv run facehall --version    # facehall 0.1.0
```

Every command below runs inside the repository with `uv run`.

## 3. Get the models

What each use needs:

| Use | Restoration model | Detector |
|---|---|---|
| `facehall enhance` (default, PyTorch) | `runs/<run>/best.safetensors` and the `best.json` next to it | YuNet |
| `facehall enhance` with ONNX, `facehall serve`, Docker | `models/x4.onnx`, `models/x8.onnx` | YuNet |

### 3.1 The face detector

```bash
uv run python scripts/download_weights.py yunet    # into $FACEHALL_WEIGHTS/yunet/
```

Set `FACEHALL_WEIGHTS` to the folder you want, for example `export
FACEHALL_WEIGHTS=$HOME/facehall-weights`; the default is the development machine's
`/mnt/storage/AI/Face/weights`. The file is checked against a pinned sha256. YuNet is MIT
licensed (`THIRD_PARTY_LICENSES.md` §3).

### 3.2 The restoration models

The trained weights are not published: they are derived from CelebA, whose terms allow
non-commercial research only (D39). There are two ways to get them.

**A. You have copies of the reference runs** (for example from the machine that trained them):

```bash
# the two run folders, or at least best.safetensors and best.json of each:
#   runs/srresnet_id_perc_robust_x4-20261126-121325/   (x4)
#   runs/srresnet_id_robust_x8-20261125-174436/        (x8)
export FACEHALL_RUNS=/path/to/runs      # if they are not in ./runs
sha256sum -c docs/models.sha256         # run in the repository root: the versions of release 0.1.0
```

**B. You train them yourself.** This needs CelebA and about 70 minutes on an RTX 6000 Ada:

1. Download the 20 parquet shards of the Hugging Face dataset `eurecom-ds/celeba` (8.92 GB),
   only if you accept the CelebA terms. Their checksums are in [`DATA.md`](DATA.md) §2.
2. Prepare the dataset (about 2 minutes):

   ```bash
   uv run python scripts/prepare_dataset.py --src /path/to/celeba_parquet --out /data/celeba
   export FACEHALL_DATA=/data            # the folder that holds celeba/
   ```

3. Download the networks the losses use. The facenet weights state no license
   (`THIRD_PARTY_LICENSES.md` §3), so check whether you may use them first.

   ```bash
   uv run python scripts/download_weights.py vgg19 facenet_vggface2
   ```

4. Train: first a short check, then the L1 start and the fine-tuning of each scale. Times are
   from an RTX 6000 Ada.

   ```bash
   uv run facehall train --config configs/train/srresnet_x4.yaml --smoke    # seconds
   uv run facehall train --config configs/train/srresnet_x4.yaml            # ~27 min
   uv run facehall train --config configs/train/srresnet_id_perc_robust_x4.yaml \
       --set train.init=runs/<your srresnet_x4 run>/best.safetensors        # ~9 min
   uv run facehall train --config configs/train/srresnet_x8.yaml            # ~27 min
   uv run facehall train --config configs/train/srresnet_id_robust_x8.yaml \
       --set train.init=runs/<your srresnet_x8 run>/best.safetensors        # ~7 min
   ```

   Every run fits a GPU with 8 GB. An interrupted run continues with
   `uv run facehall train --resume runs/<run>`.
5. Point the tools at your runs, either per command with `--ckpt runs/<run>/best.safetensors`, or
   for `--scale` with `--set models.x4=runs/<run>/best.safetensors` (and `models.x8`).

Your own runs are new weights, so their checksums differ from `docs/models.sha256`, and their
quality is not the measured one until you evaluate them (`PROJECT.md` §12, `facehall eval`).

### 3.3 ONNX exports

The REST API and the Docker images run ONNX files, without PyTorch:

```bash
uv run facehall export onnx --scale 4 -o models/x4.onnx
uv run facehall export onnx --scale 8 -o models/x8.onnx
uv run facehall export onnx --ckpt runs/<run>/best.safetensors -o models/<name>.onnx   # any run
```

Each export is compared with PyTorch and refused if they differ by more than 1e-3. Add
`--overwrite` to replace a file.

## 4. Photos

### 4.1 Basic use

```bash
uv run facehall enhance photo.jpg -o out.png --scale 4           # one photo
uv run facehall enhance photos/ -o enhanced/ --scale 8           # a folder, mirrored
uv run facehall enhance a.jpg b.png -o enhanced/ --format jpg --quality 92
```

- **Output:** the whole image upscaled ×4 or ×8 (bicubic), with every restored face pasted in.
  A 1000 × 800 photo becomes 4000 × 3200 at ×4. Outputs above 200 million pixels are refused.
- **Formats:** PNG by default; `--format jpg` or `webp` for a folder; for one file the suffix of
  `-o` decides. Inputs: PNG, JPEG, WebP, BMP, TIFF.
- **Existing outputs** are not replaced without `--overwrite`. A failed file does not stop the
  others.
- **`--device`:** `auto` (a GPU when the installed runtime can use one), `cpu` or `cuda`.

For each input it prints a line like:

```
photo.jpg -> out.png: 65 faces, 64 restored, 1 too small for the model
```

followed by the notice that the faces are a plausible reconstruction.

### 4.2 Which scale

The scale is decided by the size of the faces, not by how large you want the picture:

| Distance between the eyes in the photo | Scale |
|---|---|
| about 4–16 px | ×4 (best near 8 px) |
| about 2–8 px | ×8 (best near 4 px) |
| more than 16 px | none: such faces are left as they are (upscaled bicubically) |

A face more than twice as large or as small as the model input is reported as `too large for the
model` or `too small for the model` and left to the bicubic background. For normal portraits
facehall therefore changes nothing but the size.

### 4.3 Faces the detector misses

```bash
uv run facehall enhance photo.jpg -o out.png --scale 4 --box 120,80,18,22
uv run facehall enhance photo.jpg -o out.png --scale 4 --landmarks 124,88,132,88,128,93,125,97,131,97
```

- **`--box LEFT,TOP,WIDTH,HEIGHT`** in photo pixels, tight like a detector's box: cheek to cheek
  and forehead to chin, about 2.2 eye distances wide. The detector first looks inside the box at
  a lower threshold; if it finds nothing, the landmarks come from the box.
- **`--landmarks`:** five points: the eye centres, the nose tip and the mouth corners, in photo
  pixels.
- **One input image** only; both options can be repeated for several faces.
- **Warning:** a box without a face in it still gets a face drawn into it.

### 4.4 Options

| Option | Effect |
|---|---|
| `--watermark` | a visible "AI-enhanced" mark on the image |
| `--set color_correction=true` | match the colours of each restored face to the input |
| `--set detector.score_threshold=0.9` | fewer false faces, but more faces missed (default 0.8) |
| `--set models.backend=onnx` | use `models/x4.onnx` / `x8.onnx` instead of the checkpoints (no PyTorch) |
| `--ckpt FILE` | any model: a checkpoint (`.safetensors`) or an ONNX export (`.onnx`) |
| `--pipeline FILE` | your own pipeline config ([§11](#11-configuration)) |

On ONNX, `--device cuda` needs `onnxruntime-gpu` instead of `onnxruntime` in the environment.

### 4.5 Check the result

Look at every output before you use it:
- **Changed identity:** faces can look younger, lose glasses, or look like someone else,
  especially at ×8.
- **False faces:** a face may be drawn on a texture (a tie, a button, printed letters). On real
  photos, about 3% (×4) and 15% (×8) of the restored detections were not faces.
- **The record** lists each restored region ([§8](#8-reading-the-marks)).

### 4.6 Speed

On a Ryzen 9 9950X with an RTX 6000 Ada:
- a small photo with one face takes about 20 ms on the CPU;
- a Full HD frame with 8 faces takes 2–7 s.

Most of that time goes to finding the faces, on the CPU, with or without a GPU (`PROJECT.md` §9,
PR 5.5). A 4-core machine is at most 8% slower.

## 5. Videos

```bash
uv run facehall enhance clip.mp4 -o clip_x4.mp4 --scale 4
uv run facehall enhance videos/ -o out/ --scale 8 --video-format mkv
```

- **Needs** the `ffmpeg` program on `PATH`.
- **Inputs:** `.mp4 .mov .mkv .avi .webm .m4v`, also inside folders.
- **Output:** H.264 (CRF 18), MP4 by default, with the input's audio. The marks are written as
  container tags.
- **Processing:** each frame is restored on its own. Face tracks smooth the landmarks between
  frames, and a face is restored only in frames where it is detected.
- **Expect flicker:** the restored faces flicker more than the input, even with perfect
  landmarks.
- **Speed:** about 8 frames/s for 640 × 360 at ×4 with about 60 faces per frame (RTX 6000 Ada).
- **Settings:** `video` in the pipeline config ([§11](#11-configuration)), for example
  `--set video.crf=23` for smaller files or `--set video.audio=false`.

## 6. The web interface

*New after release 0.1.0: on the `main` branch, not yet released.*

```bash
uv run facehall ui                         # opens http://127.0.0.1:8100/#token=... in the browser
uv run facehall ui --no-browser --port 8200 --set models.backend=onnx
```

A page in the browser for the same work as `facehall enhance`: choose photos, videos or folders
on this computer, enhance them and look at the results next to the originals. It runs on this
computer only; nothing is uploaded anywhere.

**On the page:**

1. **Photos and videos:** *Choose files* or *Choose a folder* opens a file dialog of this
   computer, with shortcuts to the home, Pictures, Videos and Downloads folders. A folder
   brings every photo and video in it, subfolders included. Earlier outputs inside the chosen
   folder are skipped.
2. **Settings:**
   - the scale (×4 or ×8, [§4.2](#42-which-scale));
   - the output folder;
   - a new subfolder per run, named like `2026-11-27_15-02-14_x4` (on by default), so earlier
     results are kept;
   - replace existing outputs (only without a subfolder);
   - the photo format (PNG, JPEG or WebP, with a quality slider) and the video format;
   - the visible "AI-enhanced" mark.

   The page remembers the settings in the browser.
3. **Enhance** starts a run. Runs wait in a queue and go one at a time. Each run shows its
   progress, a tile per file and the folder it writes to. *Cancel* stops a run between files and
   within a video; a cancelled video is not written.
4. **Results:** a click on a tile opens the viewer:
   - **Compare:** the original and the result with a slider, the restored faces outlined. The
     original is shown as pixels or as a bicubic upscale, so you see what the model added;
   - **Faces:** each face before and after, enlarged;
   - **Details:** the files, sizes, model, time and the input's sha256;
   - videos play as the result or the original;
   - *Download*, and the arrow keys or buttons for the previous and next result.

   The folder button of a run opens its output folder in the file manager.

**Details:**

- **Outputs** are the same files, with the same marks ([§8](#8-reading-the-marks)), as those of
  `facehall enhance`. The default folder is `Pictures/facehall` in your home folder (`ui.output`
  in [§11](#11-configuration)).
- **Models:** those of `facehall enhance` ([§3](#3-get-the-models)): the checkpoints by default,
  or the ONNX exports with `--set models.backend=onnx`. A scale without a model is greyed out.
  A model is loaded when a run first needs it and then kept, so the first run of a scale starts
  a little later (about a second for the ×4 checkpoint on a GPU).
- **Videos** need `ffmpeg`, as in [§5](#5-videos).
- **Languages:** English and Ukrainian, chosen from the browser's language and switched with the
  button in the top bar. Light and dark themes follow the system or the theme button.
- **Access:** only from this computer. The address holds a session key (`#token=...`); without
  it the page asks for the address that `facehall ui` printed. A new start makes a new key.
- **What it can read:** any photo or video your user can read, through the page with the key.
  It writes only the outputs you ask for.
- **Memory:** the list of runs lives only while `facehall ui` runs; the files stay. Previews
  keep up to 1 GB of decoded images in memory (`ui.cache_mb`).
- **Privacy:** the log holds one line per request (method, path, status, time), without file
  names, paths or pixels.

| Option | Meaning |
|---|---|
| `--host`, `--port` | the address, `127.0.0.1:8100` by default (`ui.host`, `ui.port`) |
| `--device` | `auto`, `cpu` or `cuda`, as in [§4.4](#44-options) |
| `--no-browser` | only print the address |
| `--pipeline FILE`, `--set KEY=VALUE` | the pipeline config and changes to it ([§11](#11-configuration)) |

## 7. The desktop app

*New after release 0.1.0: on the `main` branch, not yet released. Built and checked on Linux
only: the Windows and macOS builds have not been tried yet.*

The page of the web interface ([§6](#6-the-web-interface)) in a window of its own, for
**photos only**: no browser, no terminal, no videos. It restores faces with the ONNX models
([§3.3](#33-onnx-exports)) on the CPU and needs neither PyTorch nor a GPU.

### 7.1 Build it

On the system it is for (PyInstaller builds for the system it runs on), inside the repository:

```bash
uv run --no-project scripts/build_desktop.py           # builds dist/facehall-desktop/
uv run --no-project scripts/build_desktop.py --check   # builds, then checks the build
uv run --no-project scripts/build_desktop.py --run     # runs the app from the source, no build
```

- The first build installs the app's own environment, `.venv-desktop` (about 1.1 GB, without
  PyTorch); later builds take seconds. `--no-project` keeps uv from installing the project's
  PyTorch environment for the script.
- The result is the folder `dist/facehall-desktop/` with the program `facehall-desktop`
  (`facehall-desktop.exe` on Windows; on macOS also `dist/facehall.app`). It is about 730 MB on
  Linux, most of it the window's web engine. Keep the folder together; copy or move it whole.
- **Menu launcher (Linux):** `dist/facehall-desktop/facehall-desktop --install-launcher` adds
  facehall to the desktop's applications menu, with the path of the folder where it is now
  (in `~/.local/share/applications/` and the icon in `~/.local/share/icons/`).
  `--remove-launcher` takes it out. The folder itself holds no path of the machine it was built
  on, so the launcher is made on the machine that runs the app. After moving the folder, the
  menu entry disappears: run `--install-launcher` again from the new place.
- The YuNet face detector is built in: from `FACEHALL_WEIGHTS` ([§3.1](#31-the-face-detector)),
  or downloaded and checked against its pinned sha256. `--yunet FILE` names another copy.
- The window: Qt WebEngine on Linux (in the build), Microsoft Edge WebView2 on Windows, which
  must be installed, and the system's WebKit on macOS. The macOS app is not signed, so macOS
  asks before opening it the first time.

### 7.2 Give it the models

The models are not built in. Export them ([§3.3](#33-onnx-exports)) and copy `x4.onnx` and
`x8.onnx` into the app's models folder:

| System | Models folder |
|---|---|
| Linux | `~/.local/share/facehall/models` (`$XDG_DATA_HOME/facehall/models` if set) |
| Windows | `%LOCALAPPDATA%\facehall\models` |
| macOS | `~/Library/Application Support/facehall/models` |

```bash
mkdir -p ~/.local/share/facehall/models
cp models/x4.onnx models/x8.onnx ~/.local/share/facehall/models/
```

Or set `FACEHALL_MODELS` to another folder. Start the app again after adding a model: a scale
without its model is greyed out, and the page names the folder it is looked for in.

### 7.3 Use it

Start `facehall-desktop` (or the launcher). The page works as in [§6](#6-the-web-interface),
with these differences:

- **Photos only:** a chosen folder brings its photos, subfolders included; videos are left out.
- **Dialogs:** *Choose files*, *Choose a folder* and the output folder's button open the
  system's file dialogs.
- **No download button:** the results are in the output folder already; the folder button of a
  run opens it.
- **Closing the window during a run** asks first, then cancels the run. The app waits up to
  10 s for the photo in progress; one that takes longer is not written.
- **Settings and language** are kept between starts. The language follows the system's (English
  or Ukrainian) until you switch it in the top bar.
- **Speed:** the restoration runs on the CPU, as `facehall enhance` does with
  `--set models.backend=onnx --device cpu`.

**Details:**

- **Outputs and marks** are those of `facehall enhance` ([§8](#8-reading-the-marks)), by
  default in `Pictures/facehall` in your home folder.
- **Access:** the app's page is served on `127.0.0.1:8101` for its own window only, with a
  session key per start. If another program holds the port, the app takes a free one, and the
  settings are not found for that start.
- **The app's folder** (the parent of the models folder) also holds `webview/`, the window's
  storage with the page's settings, and on Windows `desktop.log`. Elsewhere the log goes to the
  terminal, if there is one. It holds no file names, paths or pixels.

| Option | Meaning |
|---|---|
| `--self-check` | open the window, check the page, every model and the detector, then close; exit code 0 if everything works. Run it first on a new machine |
| `--set KEY=VALUE`, `--pipeline FILE` | the pipeline config and changes to it ([§11](#11-configuration)) |
| `--install-launcher`, `--remove-launcher` | Linux: add the app, where it is now, to the applications menu, or take it out ([§7.1](#71-build-it)) |
| `--gui NAME` | pywebview's window backend (`qt` on Linux by default) |
| `--debug` | with the window's web inspector |
| `--version` | the version |

With `build_desktop.py --run`, the app's options follow `--`, e.g. `--run -- --debug`.

### 7.4 On another machine

**Another Debian or Ubuntu machine:** the Debian package ([§7.5](#75-the-debian-package))
installs the app, the models and the menu entry in one step, on Ubuntu 24.04 and newer and on
Debian 13.

**Another Linux machine, without a package:** copy the built folder and the models; nothing
else is needed (no PyTorch, uv, GPU or internet).

1. **Check glibc** there: `ldd --version`. The build carries some libraries of the build
   machine's system (GLib, GnuTLS, ALSA, …), so it needs a glibc at least as new as the build
   machine's: **2.43** for a build made on Ubuntu 26.04. On an older system, such as Ubuntu
   24.04 (glibc 2.39), build the app there instead ([§7.1](#71-build-it)).
2. **Pack and copy** the folder with `tar`, which keeps its symbolic links (a copy through a
   FAT or exFAT stick does not), together with the models:

   ```bash
   tar -C dist -czf facehall-desktop.tar.gz facehall-desktop
   scp facehall-desktop.tar.gz models/x4.onnx models/x8.onnx user@host:
   ```

3. **There:**

   ```bash
   tar -xzf facehall-desktop.tar.gz
   mkdir -p ~/.local/share/facehall/models && mv x4.onnx x8.onnx ~/.local/share/facehall/models/
   facehall-desktop/facehall-desktop --self-check        # the page, the models, the detector
   facehall-desktop/facehall-desktop --install-launcher  # the menu entry, optional
   ```

**Windows, macOS or an older Linux:** build the app on that machine ([§7.1](#71-build-it)):
install uv and git, clone the repository, run `build_desktop.py --check`, which downloads about
1.1 GB and the YuNet detector, then copy `x4.onnx` and `x8.onnx` into the models folder of
[§7.2](#72-give-it-the-models). Exporting the models there instead needs the full environment
with PyTorch and the reference runs. The Windows and macOS builds have not been tried yet.

**Someone else's machine:** the builds and the models are for local use (D13, D39). The models
are for non-commercial research only, and the license terms of Qt (LGPL) and Chromium for
giving the app to someone else have not been reviewed (`THIRD_PARTY_LICENSES.md` §4.7). Decide
that first.

### 7.5 The Debian package

One file with the app, both reference models and the menu entry, for Ubuntu 24.04 and newer and
Debian 13 (amd64). It is built in a container of Ubuntu 24.04, so that the system libraries it
carries run there too; the build needs Docker, git and the models of [§3.3](#33-onnx-exports):

```bash
uv run --no-project scripts/build_deb.py          # dist/facehall-desktop_<version>_amd64.deb
uv run --no-project scripts/build_deb.py --test ubuntu:24.04 debian:13 ubuntu:26.04
```

- The first build pulls `ubuntu:24.04` and installs the window's libraries into an image
  (`facehall-desktop-deb:ubuntu24.04`); it uses this machine's uv cache for the Python packages.
- The app is built and self-checked in the container, as this user, with the sources mounted
  read only; the models must be the reference ones of `docs/models.sha256`.
- The version is facehall's, the commit date and the commit (`0.1.0+git20261130.741f787`),
  with `.dirty` when the tracked files have changes.
- `--test IMAGE…` installs the package with apt in a fresh container of each image and runs the
  app's `--self-check` there; `--deb FILE` tests a package already built.

**Install** on the other machine (apt installs the few system libraries it needs, see below):

```bash
sudo apt install ./facehall-desktop_<version>_amd64.deb
facehall-desktop --self-check     # optional: the page, the models, the detector
```

Then start *facehall* from the applications menu, or `facehall-desktop` in a terminal.
Remove it with `sudo apt remove facehall-desktop`; the user's settings and models folder stay.

**What it installs:**

| Path | What |
|---|---|
| `/opt/facehall-desktop/` | the app, and the models in `models/` |
| `/usr/bin/facehall-desktop` | a link to the app |
| `/usr/share/applications/facehall-desktop.desktop`, `/usr/share/icons/hicolor/512x512/apps/facehall-desktop.png` | the menu entry and its icon |
| `/usr/share/doc/facehall-desktop/` | the copyright notice, the third-party licenses, the model card, the models' checksums |

- **Models:** a model in the user's models folder ([§7.2](#72-give-it-the-models)) is used
  instead of the package's, so a newer export can be tried without rebuilding the package.
- **Not for publishing:** the package holds the trained weights, which are for non-commercial
  research only. It is meant for your own machines (D13, D39).

## 8. Reading the marks

Every output says that it is AI-enhanced:

| Format | Marks |
|---|---|
| PNG | text chunks `AI-enhanced`, `Description`, `Software`, `facehall` (the record); XMP; EXIF |
| JPEG, WebP | XMP and EXIF |
| Videos | container tags `ai_enhanced`, `description`, `digital_source_type`, `facehall` |

- **XMP** carries the IPTC digital source type `compositeWithTrainedAlgorithmicMedia`, which
  XMP-aware tools show.
- **The record** holds:
  - the notice and the facehall version;
  - the model: its name, the sha256 of its weights and, for ONNX, of the file;
  - the parameters;
  - the sha256 and size of the input;
  - for each face: how it was found, its score, whether it was restored, and the changed region.

  It holds no file names, landmarks or image content.

Read the record of an image:

```bash
uv run python -c "from facehall import marking; import json, sys; \
print(json.dumps(marking.read_record(sys.argv[1]), indent=1))" out.png
```

The `model.sha256` and `model.onnx_sha256` values identify the model version
(`MODEL_CARD.md` §12). Re-encoding the image in another program may drop the marks.

## 9. The REST API

```bash
uv run facehall serve                      # http://127.0.0.1:8000, both scales, ONNX models
uv run facehall serve --scale 4 --port 9000 --device cpu
```

- **Models:** it loads `models/x4.onnx` and `models/x8.onnx` (or `$FACEHALL_MODELS/...`) and
  warms them up. It answers within about a second on the CPU and two on a GPU.
- **No authentication:** keep it on `127.0.0.1`. Bound to another address, anyone who can reach
  it can send photos, and the service only logs a warning.
- **Try it by hand:** at `http://127.0.0.1:8000/docs`. That page loads its script from a CDN.

### 9.1 Endpoints

| Endpoint | Answer |
|---|---|
| `POST /enhance` | the enhanced photo |
| `GET /health` | `{"status": "ok", "scales": [4, 8], "pending": 0}` |
| `GET /version` | the facehall version, the models with their checksums and device, the limits, the notice |

`POST /enhance` takes **the photo's bytes as the request body**, not a form. Query parameters:

| Parameter | Values | Default |
|---|---|---|
| `scale` | `4` or `8` | the smallest scale served |
| `format` | `png`, `jpeg`, `webp` | `png` |
| `quality` | 1–100 (JPEG and WebP) | 95 |
| `watermark` | `true` / `false` | `false` |
| `box` | `LEFT,TOP,WIDTH,HEIGHT`, repeatable | detection |

```bash
curl --data-binary @photo.jpg "http://127.0.0.1:8000/enhance?scale=4" -o enhanced.png
curl --data-binary @photo.jpg \
    "http://127.0.0.1:8000/enhance?scale=8&format=jpeg&box=120,80,18,22" -o enhanced.jpg
curl -s -D - -o /dev/null --data-binary @photo.jpg "http://127.0.0.1:8000/enhance"   # headers only
```

From Python, without extra packages:

```python
import urllib.request

with open("photo.jpg", "rb") as f:
    request = urllib.request.Request(
        "http://127.0.0.1:8000/enhance?scale=4", data=f.read(), method="POST"
    )
with urllib.request.urlopen(request, timeout=150) as answer:
    print(answer.headers["X-Facehall-Faces"])  # e.g. "3 faces, 3 restored"
    open("enhanced.png", "wb").write(answer.read())
```

**Answer headers:**
- `X-AI-Enhanced: true`;
- `X-Facehall-Notice`: the plausible-reconstruction notice;
- `X-Facehall-Model`: the model and its scale;
- `X-Facehall-Faces`: the face counts, as printed by `facehall enhance`.

The image carries the same marks as the command's outputs.

**Errors:**

| Status | Meaning |
|---|---|
| 400 | bad parameters, a scale that is not served, or a photo that cannot be decoded |
| 413 | the upload is larger than 25 MB, or the output would exceed 2^27 pixels (a 4K photo at ×4, a 1080p one at ×8) |
| 415 | not a supported image, or a form upload (use `--data-binary`) |
| 503 | busy: the queue of 8 is full, or the answer took more than 120 s; retry after the `Retry-After` seconds |

The limits are in `serve` of the pipeline config, for example `--set serve.queue=2`.

**Privacy:**
- Uploads are processed in memory and dropped with the answer; nothing is written to disk.
- The log holds one line per request (method, path, status, time), without images, file names,
  boxes or face positions.
- ONNX Runtime's and FastAPI's telemetry are off.

## 10. Docker

Two images run the REST API without PyTorch: `facehall:cpu` (about 0.7 GB) and `facehall:gpu`
(about 4.6 GB, CUDA through ONNX Runtime). They hold no weights: you mount them.

```bash
docker build -f docker/Dockerfile.cpu -t facehall:cpu .   # about 40 s the first time
docker build -f docker/Dockerfile.gpu -t facehall:gpu .   # about 8 min the first time

# the container runs as uid 10001: the mounted files, and the folders above them, must be
# readable by it
chmod 755 models "$FACEHALL_WEIGHTS/yunet" && chmod 644 models/*.onnx "$FACEHALL_WEIGHTS"/yunet/*

docker run --rm -p 127.0.0.1:8000:8000 --read-only --tmpfs /tmp \
    -v "$PWD/models:/models:ro" -v "$FACEHALL_WEIGHTS/yunet:/weights/yunet:ro" facehall:cpu
docker run --rm --gpus all -p 127.0.0.1:8000:8000 --read-only --tmpfs /tmp \
    -v "$PWD/models:/models:ro" -v "$FACEHALL_WEIGHTS/yunet:/weights/yunet:ro" facehall:gpu
```

- **Ports:** always publish the port on `127.0.0.1`, as above. Inside the container the service
  listens on all addresses, and it has no authentication.
- **Use:** the same `curl` commands as in [§9](#9-the-rest-api), about a second (CPU) or two
  (GPU) after the start. Docker's own health check runs every 30 s, so `docker ps` shows
  `healthy` after the first check.
- **GPU image:** needs `--gpus all` and the NVIDIA Container Toolkit. Without a GPU it stops at
  start with "could not start the CUDA provider".
- **Options:** give the whole command after the image name; keep `--host 0.0.0.0` inside the
  container, for example `... facehall:cpu facehall serve --host 0.0.0.0 --port 8000 --scale 4`.
- **Self-check:** `uv run python scripts/smoke_image.py --image facehall:cpu --models models`.
  It checks the answer, the marks, the user and the logs.

## 11. Configuration

All settings are in `configs/pipeline/default.yaml`. Change one per command with
`--set KEY=VALUE` (repeatable), or copy the file and pass `--pipeline my.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `detector.score_threshold` | 0.8 | detection score for a face; lower finds more faces and more false ones |
| `detector.box_score_threshold` | 0.3 | the same inside a `--box` |
| `max_downscale`, `max_upscale` | 2.0 | how much larger or smaller than the model input a face may be |
| `max_output_pixels` | 200,000,000 | largest output of `facehall enhance` |
| `color_correction` | false | match the colours of each restored face to the input |
| `models.backend` | torch | `torch` (checkpoints) or `onnx` (exports) for `--scale` |
| `models.x4`, `models.x8` | the reference runs | checkpoints for `--scale` |
| `models.onnx_x4`, `models.onnx_x8` | `models/x4.onnx`, `models/x8.onnx` | ONNX files for `--scale` and `serve` |
| `video.*` | see the file | tracking, codec (`libx264`, `libx265`), `crf`, `preset`, `audio` |
| `serve.*` | see the file | host, port, scales, upload and output limits, queue, timeout |
| `ui.*` | see the file | `facehall ui`: host, port, default output folder, preview sizes, `cache_mb`; `desktop_port` of the desktop app |

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FACEHALL_WEIGHTS` | `/mnt/storage/AI/Face/weights` | third-party weights (YuNet and the training and metric networks) |
| `FACEHALL_RUNS` | `runs` | the folder of the reference runs |
| `FACEHALL_MODELS` | `models` (the desktop app: its models folder, [§7.2](#72-give-it-the-models)) | the folder of the ONNX exports |
| `FACEHALL_DATA` | `/mnt/storage/AI/Face` | datasets, for training and evaluation |
| `ORT_DISABLE_TELEMETRY` | set to `1` by facehall | ONNX Runtime telemetry; an explicit value is kept |

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| An error naming `face_detection_yunet_2026may.onnx` or a `best.safetensors` / `.onnx` file | The weights are not where the config looks: [§3](#3-get-the-models), `FACEHALL_WEIGHTS`, `FACEHALL_RUNS`, `FACEHALL_MODELS` |
| `0 faces` | The detector found nothing: try the other scale, or give a `--box` |
| `too large for the model` | The face is larger than the model handles: use ×4 instead of ×8, or leave it; such faces need no restoration |
| `too small for the model` | Use ×8 instead of ×4 |
| Faces drawn where there are none | False detections: raise `detector.score_threshold`, or give the faces with `--box` |
| `this onnxruntime has no CUDA provider` | `--device cuda` with ONNX needs `onnxruntime-gpu`; or use `--device cpu` |
| `video needs the ffmpeg program on PATH` | Install `ffmpeg` |
| API answers 415 | Send the bytes: `curl --data-binary @photo.jpg`, not `-F` |
| API answers 413 | A smaller photo, a smaller scale, or a higher `serve.max_output_pixels` (more memory) |
| API answers 503 | Busy; retry later, or raise `serve.queue` |
| Container: `Permission denied: /models/...` | Make the mounted files readable by uid 10001 ([§10](#10-docker)) |
| GPU container stops at start | Run it with `--gpus all`; check the NVIDIA Container Toolkit |
| Web page: "Open the address that facehall ui printed" | The address lacks the session key, or `facehall ui` was started again: open the address it printed last |
| `facehall ui`: `address already in use` | Another `facehall ui` runs, or the port is taken: stop it or use `--port` |
| Web page: a scale is greyed out | No model of that scale is found: [§3](#3-get-the-models) |
| Desktop app: a scale is greyed out | No `x4.onnx` / `x8.onnx` in its models folder: [§7.2](#72-give-it-the-models), then start it again |
| Desktop app: the window stays empty or does not open | Run `facehall-desktop --self-check` from a terminal and read its log; on Windows install the WebView2 Runtime |
| Desktop app: the settings are gone | Another program held port 8101 at that start ([§7.3](#73-use-it)) |
| Desktop app: an error that `GLIBC_2.43` (or another `GLIBC_` version) is not found | The system is older than the build machine: build the app on it ([§7.4](#74-on-another-machine)) |
| Desktop app: the menu entry disappeared | The app's folder was moved or deleted: run `--install-launcher` from where it is now |
| `build_desktop.py`: `uv was not found` | Install uv ([§1](#1-what-you-need)) |
