import argparse
import csv
import os
import random
from collections import defaultdict

from PIL import Image


def _safe_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


def read_clean_rows(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("ten_file", "")).strip().lower() == "ten_file":
                continue
            label_raw = row.get("muc_do_tac_dung_phu", "")
            try:
                label = int(float(label_raw))
            except Exception:
                continue
            if label < 0:
                continue
            rows.append(
                {
                    "ten_file": str(row.get("ten_file", "")).strip(),
                    "bbox_x": _safe_int(row.get("bbox_x", 0), 0),
                    "bbox_y": _safe_int(row.get("bbox_y", 0), 0),
                    "bbox_w": _safe_int(row.get("bbox_w", 0), 0),
                    "bbox_h": _safe_int(row.get("bbox_h", 0), 0),
                    "label": label,
                }
            )
    return rows


def stratified_split(rows, test_ratio=0.2, seed=42):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)

    train, test = [], []
    for _, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        if n <= 1:
            train.extend(items)
            continue
        n_test = max(1, int(round(n * test_ratio)))
        if n_test >= n:
            n_test = n - 1
        test.extend(items[:n_test])
        train.extend(items[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def crop_and_save(row, src_dir, dst_dir, out_name):
    src_path = os.path.join(src_dir, row["ten_file"])
    if not os.path.exists(src_path):
        return False

    with Image.open(src_path) as im:
        im = im.convert("RGB")
        w, h = im.size

        x = max(0, min(row["bbox_x"], w - 1))
        y = max(0, min(row["bbox_y"], h - 1))
        bw = max(1, row["bbox_w"])
        bh = max(1, row["bbox_h"])

        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 <= x or y2 <= y:
            return False

        crop = im.crop((x, y, x2, y2))
        crop.save(os.path.join(dst_dir, out_name), quality=95)
    return True


def build_pill_base_x(csv_path, image_dir, out_root, test_ratio=0.2, seed=42):
    rows = read_clean_rows(csv_path)
    if not rows:
        raise RuntimeError("Khong doc duoc mau hop le tu CSV.")

    os.makedirs(out_root, exist_ok=True)
    train_dir = os.path.join(out_root, "train")
    test_dir = os.path.join(out_root, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    train_rows, test_rows = stratified_split(rows, test_ratio=test_ratio, seed=seed)

    train_txt = os.path.join(out_root, "train.txt")
    test_txt = os.path.join(out_root, "test.txt")

    def out_name_for_row(prefix: str, index: int, ten_file: str) -> str:
        base = os.path.basename(str(ten_file).strip())
        stem, ext = os.path.splitext(base)
        if stem.upper().startswith("VAIPE_P_") and ext.lower() in (".jpg", ".jpeg", ".png"):
            return stem + ".jpg"
        return f"{prefix}_{index:06d}.jpg"

    n_train_ok, n_test_ok = 0, 0
    with open(train_txt, "w", encoding="utf-8") as f_train:
        for i, row in enumerate(train_rows):
            out_name = out_name_for_row("train", i, row["ten_file"])
            if crop_and_save(row, image_dir, train_dir, out_name):
                f_train.write(f"train/{out_name} {row['label']}\n")
                n_train_ok += 1

    with open(test_txt, "w", encoding="utf-8") as f_test:
        for i, row in enumerate(test_rows):
            out_name = out_name_for_row("test", i, row["ten_file"])
            if crop_and_save(row, image_dir, test_dir, out_name):
                f_test.write(f"test/{out_name} {row['label']}\n")
                n_test_ok += 1

    print(f"Prepared Pill_Base_X at: {out_root}")
    print(f"Train samples: {n_train_ok}")
    print(f"Test samples : {n_test_ok}")
    print(f"train.txt -> {train_txt}")
    print(f"test.txt  -> {test_txt}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=r"d:\files\data\nhan_muc_do.csv")
    parser.add_argument("--images", default=r"d:\files\data\vaipe")
    parser.add_argument("--out", default=r"d:\files\data\cg_imif\Pill_Base_X")
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_pill_base_x(
        csv_path=args.csv,
        image_dir=args.images,
        out_root=args.out,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
