'''
Set-Location -LiteralPath "<đường link dẫn đến file>"
Remove-Item -LiteralPath ".\.venv" -Recurse -Force -ErrorAction SilentlyContinue
py -3.12 -m venv C:\venv_nlp312
C:\venv_nlp312\Scripts\python.exe -m pip --version
C:\venv_nlp312\Scripts\python.exe -m pip install -r requirements.txt
C:\venv_nlp312\Scripts\python.exe -c "import gensim; print('gensim', gensim.__version__)"
C:\venv_nlp312\Scripts\python.exe scripts/run_vectorization.py --methods tfidf,word2vec
'''
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# tên module -> tên gói pip
CORE = {"pandas": "pandas", "numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn",
        "joblib": "joblib", "requests": "requests", "openpyxl": "openpyxl",
        "matplotlib": "matplotlib", "nltk": "nltk", "pyvi": "pyvi",
        "wordcloud": "wordcloud", "streamlit": "streamlit"}
# PhoBERT cần sentence-transformers + torch
PHOBERT = {"sentence_transformers": "sentence-transformers", "transformers": "transformers", "torch": "torch"}
GENSIM = {"gensim": "gensim==4.4.0"}
GENSIM_MAX_PYTHON = (3, 12)  # gensim chưa có bản cài sẵn cho Python 3.13 trở lên -> pip phải biên dịch và dễ lỗi


def missing(mods):
    return [pkg for mod, pkg in mods.items() if importlib.util.find_spec(mod) is None]


def pip_install(pkgs, python=None, binary_only=False):
    """Trả về True nếu cài thành công. binary_only=True: chỉ lấy bản cài sẵn, tuyệt đối không biên dịch."""
    if not pkgs:
        return True
    python = python or sys.executable
    print("Python đang dùng:", python)
    print("Cài:", ", ".join(pkgs))
    cmd = [python, "-m", "pip", "install", *pkgs]
    if binary_only:
        cmd.insert(4, "--only-binary=:all:")
    if subprocess.call(cmd) == 0:
        return True
    return subprocess.call(cmd + ["--user"]) == 0  # lỗi quyền ghi thì thử lại với --user


def python_ok_for_gensim():
    return sys.version_info[:2] <= GENSIM_MAX_PYTHON


def find_python312():
    """Tìm Python 3.12 trên máy (Windows: py launcher; Linux/macOS: python3.12). Trả về lệnh dạng list hoặc None."""
    for cmd in (["py", "-3.12"], ["python3.12"]):
        if shutil.which(cmd[0]) and subprocess.call(cmd + ["-c", "import sys; assert sys.version_info[:2]==(3,12)"],
                                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
            return cmd
    return None


def venv_dir():
    """Thư mục môi trường ảo. Đặt ở đường dẫn NGẮN, không dấu, không '[ ]' để pip không bị lỗi (đường dẫn dự án rất dài)."""
    override = os.environ.get("NLP_VENV_DIR")
    if override:
        return Path(override)
    return Path("C:/venv_nlp312") if os.name == "nt" else Path.home() / ".venv_nlp312"


def venv_python_path(directory):
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def pip_works(python):
    return subprocess.call([str(python), "-m", "pip", "--version"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL) == 0


def make_venv(with_phobert=False):
    """Tạo (hoặc sửa) môi trường ảo Python 3.12, cài đủ thư viện kể cả gensim, kiểm tra lại gensim.
    Trả về đường dẫn python của môi trường ảo."""
    py312 = find_python312()
    if py312 is None:
        sys.exit("Không tìm thấy Python 3.12. Hãy cài Python 3.12 từ python.org (tick 'Add python.exe to PATH'), "
                 "đóng và mở lại PowerShell, rồi chạy lại: python setup_env.py --venv")
    directory = venv_dir()
    python = venv_python_path(directory)
    if directory.exists() and not pip_works(python):
        print(f"Môi trường {directory} bị hỏng (pip lỗi), tạo lại từ đầu.")
        shutil.rmtree(directory, ignore_errors=True)
    if not python.exists():
        print(f"Tạo môi trường ảo Python 3.12 tại {directory}")
        subprocess.check_call(py312 + ["-m", "venv", str(directory)])
    if not pip_works(python):
        sys.exit(f"pip trong {directory} vẫn lỗi. Hãy xóa thư mục này rồi chạy lại, hoặc đặt NLP_VENV_DIR sang thư mục khác.")

    packages = list(CORE.values()) + list(GENSIM.values()) + (list(PHOBERT.values()) if with_phobert else [])
    if not pip_install(packages, python=str(python)):
        sys.exit("Cài thư viện thất bại. Xem lỗi phía trên (kiểm tra mạng) rồi chạy lại lệnh này.")
    check = subprocess.run([str(python), "-c", "import gensim; print(gensim.__version__)"], capture_output=True, text=True)
    if check.returncode != 0:
        sys.exit("Đã cài xong nhưng vẫn không import được gensim:\n" + check.stderr[-500:])
    print(f"OK: gensim {check.stdout.strip()} đã sẵn sàng trong {directory}")
    print("\nChạy dự án bằng đúng Python này (không cần kích hoạt venv):")
    print(f'  {python} scripts/run_vectorization.py --methods tfidf,word2vec')
    return python


if __name__ == "__main__":
    if "--venv" in sys.argv:
        venv_python = make_venv(with_phobert="--vectors" in sys.argv)
        if "--vectorize" in sys.argv:  # tạo venv xong chạy luôn Vectorization
            sys.exit(subprocess.call([str(venv_python), str(ROOT / "scripts" / "run_vectorization.py"),
                                      "--methods", "tfidf,word2vec"], cwd=str(ROOT)))
        if "--run" in sys.argv:
            subprocess.call([str(venv_python), "-m", "streamlit", "run", str(ROOT / "app" / "app.py")])
        sys.exit(0)

    ok = pip_install(missing(CORE))
    still = missing(CORE)
    if still:
        sys.exit(f"Vẫn thiếu: {still}. Nếu báo externally-managed-environment, hãy tạo venv: python -m venv .venv")
    print("OK: đủ thư viện cho TV1.")

    if "--vectors" in sys.argv:
        pip_install(missing(PHOBERT), binary_only=True)
        if missing(PHOBERT):
            print(f"CẢNH BÁO: chưa cài được {missing(PHOBERT)} (có thể Python {sys.version_info.major}.{sys.version_info.minor} chưa có bản cài sẵn). "
                  "PhoBERT sẽ bị bỏ qua; dùng 'python setup_env.py --venv' (Python 3.12) để chạy đủ.")
        if python_ok_for_gensim():
            pip_install(missing(GENSIM), binary_only=True)
        else:
            print(f"Bỏ qua gensim vì Python {sys.version_info.major}.{sys.version_info.minor} chưa có bản cài sẵn "
                  "(tránh lỗi Visual C++). Word2Vec dùng file có sẵn; muốn huấn luyện lại hãy dùng --venv.")

    if "--run" in sys.argv:
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py")])
