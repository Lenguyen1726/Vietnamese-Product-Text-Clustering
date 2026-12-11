# Cài thư viện bằng ĐÚNG bản Python đang chạy file này, rồi mở ứng dụng demo
# Chạy: python setup_env.py          (chỉ cài)
#       python setup_env.py --run    (cài xong mở demo)
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# tên module -> tên gói pip
CORE = {"pandas": "pandas", "numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn",
        "joblib": "joblib", "requests": "requests", "openpyxl": "openpyxl",
        "matplotlib": "matplotlib", "nltk": "nltk", "pyvi": "pyvi",
        "wordcloud": "wordcloud", "streamlit": "streamlit"}


def missing(mods):
    return [pkg for mod, pkg in mods.items() if importlib.util.find_spec(mod) is None]


def pip_install(pkgs):
    if not pkgs:
        return
    print("Python đang dùng:", sys.executable)
    print("Cài:", ", ".join(pkgs))
    cmd = [sys.executable, "-m", "pip", "install", *pkgs]
    if subprocess.call(cmd) != 0:  # lỗi quyền ghi thì thử lại với --user
        subprocess.check_call(cmd + ["--user"])


if __name__ == "__main__":
    pip_install(missing(CORE))
    still = missing(CORE)
    if still:
        sys.exit(f"Vẫn thiếu: {still}. Nếu báo externally-managed-environment, hãy tạo venv: python -m venv .venv")
    print("OK: đủ thư viện cho TV1.")
    if "--run" in sys.argv:
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py")])
