# python run_all.py   (toàn bộ phần TV1: thu thập -> tiền xử lý -> TF-IDF -> EDA, kết quả chép vào output/)
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for step in ["collect_data", "preprocess_data", "run_vectorization", "run_eda"]:
    print("\n=====", step, "=====")
    if subprocess.run([sys.executable, f"scripts/{step}.py"], cwd=root).returncode != 0:
        sys.exit("Dừng ở bước này. Xem lỗi phía trên.")
print("\nXong. Mở giao diện: streamlit run app/app.py")
