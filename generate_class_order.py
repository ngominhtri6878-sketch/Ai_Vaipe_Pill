"""
Script xử lý dữ liệu VAIPE: đọc annotations (bbox + ten_thuoc), gán mức độ tác dụng phụ
từ severity_mapping.json (AEOLUS), xuất file CSV chuẩn cho huấn luyện.

Thay thế dictionary code cứng bằng từ điển chuẩn hóa từ AEOLUS.
"""

import json
import os
import os.path as osp
import csv
import argparse
from PIL import Image


# Alias tên thuốc VAIPE -> AEOLUS (nếu khác)
VAIPE_TO_AEOLUS = {
    "Paracetamol": "Acetaminophen",
    "Vitamin-C": "Ascorbic_Acid",
}


def load_severity_mapping(path="severity_mapping.json"):
    """Nạp từ điển Severity chuẩn hóa từ AEOLUS."""
    if not osp.isfile(path):
        raise FileNotFoundError(f"Khong tim thay {path}. Chay build_severity_from_aeolus.py truoc.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_label(label):
    """Chuyển tên VAIPE sang tên AEOLUS nếu cần."""
    return VAIPE_TO_AEOLUS.get(label, label)


def main():
    parser = argparse.ArgumentParser(description="Xu ly VAIPE voi severity_mapping tu AEOLUS")
    parser.add_argument("--severity-json", default="severity_mapping.json",
                        help="Duong dan file severity_mapping.json")
    parser.add_argument("--input-csv", default="data/nhan_muc_do.csv",
                        help="File CSV dau vao (ten_file, bbox_x, bbox_y, bbox_w, bbox_h, ten_thuoc)")
    parser.add_argument("--output-csv", default=None,
                        help="File CSV dau ra (mac dinh ghi de input-csv)")
    parser.add_argument("--thu-muc-anh", default="data/vaipe",
                        help="Thu muc chua anh VAIPE")
    args = parser.parse_args()

    # Load tu dien Severity chuan hoa tu AEOLUS
    SEVERITY_MAPPING = load_severity_mapping(args.severity_json)
    print(f"  Da tai {len(SEVERITY_MAPPING)} thuoc tu severity_mapping.json")

    output_path = args.output_csv or args.input_csv

    if not osp.isfile(args.input_csv):
        print(f"  [!] Khong tim thay {args.input_csv}")
        return

    rows = []
    with open(args.input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            label = row.get("ten_thuoc", "").strip()
            aeolus_label = resolve_label(label)
            # Neu khong co trong AEOLUS, mac dinh la 1 (Trung binh)
            severity_class = SEVERITY_MAPPING.get(aeolus_label, 1)
            row["muc_do_tac_dung_phu"] = severity_class
            rows.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Da ghi {len(rows)} mau vao {output_path}")


if __name__ == "__main__":
    main()
