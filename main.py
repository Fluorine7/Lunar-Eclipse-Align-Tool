# main.py
import tkinter as tk
from ui import UniversalLunarAlignApp
from utils_common import force_garbage_collection
try:
    from ttkthemes import ThemedTk
except Exception:
    ThemedTk = None

import platform
IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"

def main():
    try:
        if ThemedTk is not None:
            root = ThemedTk(theme=("winnative" if IS_WINDOWS else "aqua" if IS_MACOS else "arc"))
        else:
            raise ImportError("ttkthemes not available")
    except Exception as e:
        print(f"主题加载失败，使用默认样式: {e}")
        root = tk.Tk()

    app = UniversalLunarAlignApp(root)

    def on_closing():
        force_garbage_collection()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_closing)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("程序被用户中断")
    finally:
        force_garbage_collection()

if __name__ == "__main__":
    main()
