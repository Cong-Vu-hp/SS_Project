import os
import sys

if sys.platform.startswith("linux"):
    os.environ["GSETTINGS_SCHEMA_DIR"] = "/usr/share/glib-2.0/schemas"
    os.environ["QT_QPA_PLATFORMTHEME"] = ""
    os.environ.pop("GTK_PATH", None)

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication
from ui.app_window import AudioLabWindow


def resource_path(relative_path):
    """Lấy đường dẫn tài nguyên tương thích cả khi chạy Python thường và PyInstaller."""
    base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base_path, relative_path)


def main():
    app = QApplication(sys.argv)
    icon_file = resource_path(os.path.join("assets", "icon.png"))
    if os.path.exists(icon_file):
        app.setWindowIcon(QIcon(icon_file))

    window = AudioLabWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()