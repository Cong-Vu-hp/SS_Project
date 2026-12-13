import os
import sys

os.environ["GSETTINGS_SCHEMA_DIR"] = "/usr/share/glib-2.0/schemas"
os.environ["QT_QPA_PLATFORMTHEME"] = ""
os.environ.pop("GTK_PATH", None)

from PyQt6.QtWidgets import QApplication
from ui.app_window import AudioLabWindow


def main():
    app = QApplication(sys.argv)
    window = AudioLabWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()