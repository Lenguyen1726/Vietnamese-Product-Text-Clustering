# Các hàm đọc / lưu dữ liệu
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Chưa có file {path}. Hãy chạy bước trước đó.")
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"listing_id": str})


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig để Excel đọc đúng tiếng Việt


def save_excel(sheets, path):
    """sheets là dict {tên sheet: DataFrame}"""
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    for name, df in sheets.items():
        ws = wb.create_sheet(name[:31])
        ws.append(list(df.columns))
        for r, row in enumerate(df.itertuples(index=False), start=2):
            for c, value in enumerate(row, start=1):
                if pd.isna(value):
                    continue
                if isinstance(value, str):
                    value = ILLEGAL_CHARACTERS_RE.sub("", value)[:32000]  # giới hạn 1 ô Excel
                    cell = ws.cell(r, c, value)
                    cell.data_type = "s"  # tránh Excel hiểu "=..." là công thức
                else:
                    cell = ws.cell(r, c, value)
                cell.font = Font(name="Arial")
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for i, col in enumerate(df.columns, start=1):
            cell = ws.cell(1, i)
            cell.font = Font(name="Arial", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            long_text = col in ("description", "product_details", "clean_text", "tokens")
            ws.column_dimensions[cell.column_letter].width = 70 if long_text else 28
        if "description" in df.columns:
            for r in range(2, ws.max_row + 1):
                ws.row_dimensions[r].height = 60
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def table_md(df):
    """Bảng markdown; thiếu thư viện tabulate thì tự viết bảng"""
    try:
        return df.to_markdown(index=False)
    except ImportError:
        head = "| " + " | ".join(map(str, df.columns)) + " |"
        line = "|" + "---|" * len(df.columns)
        rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
        return "\n".join([head, line, *rows])
