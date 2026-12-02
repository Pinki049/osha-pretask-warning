import math
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from schema import FIELDS, clean_text

PROCESSED = Path("data/processed")


def build(csv_name, xlsx_name):
    df = pd.read_csv(PROCESSED / csv_name)
    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    lists = wb.create_sheet("lists")

    headers = ["record_id", "abstract", "cause", "activity", "equipment", "missing_control", "notes"]
    ws.append(headers)
    for _, row in df.iterrows():
        ws.append([int(row["record_id"]), clean_text(row["abstract"]), None, None, None, None, None])

    for col_idx, field in enumerate(FIELDS, start=1):
        options = list(FIELDS[field].keys())
        lists.cell(row=1, column=col_idx, value=field)
        for i, opt in enumerate(options, start=2):
            lists.cell(row=i, column=col_idx, value=opt)
        letter = get_column_letter(col_idx)
        formula = f"=lists!${letter}$2:${letter}${len(options) + 1}"
        dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True)
        dv.error = "Pick a value from the dropdown list."
        target_col = get_column_letter(headers.index(field) + 1)
        dv.add(f"{target_col}2:{target_col}{len(df) + 1}")
        ws.add_data_validation(dv)

    widths = {"A": 12, "B": 90, "C": 22, "D": 26, "E": 28, "F": 30, "G": 30}
    for letter, width in widths.items():
        ws.column_dimensions[letter].width = width

    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
    for r in range(2, len(df) + 2):
        text_len = len(str(ws.cell(row=r, column=2).value or ""))
        ws.row_dimensions[r].height = max(45, 15 * math.ceil(text_len / 95))
        for c in range(1, 8):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"

    wb.save(PROCESSED / xlsx_name)
    print("wrote", PROCESSED / xlsx_name, "rows:", len(df))


if __name__ == "__main__":
    build("test_labelling_sheet.csv", "MY_labels_150.xlsx")
    build("friend_labelling_sheet.csv", "FRIEND_labels_50.xlsx")
