"""The entry script of the desktop app's PyInstaller build (D45): ``facehall.desktop.main``."""

import sys

from facehall.desktop import main

if __name__ == "__main__":
    sys.exit(main())
