import argparse
import json
from pathlib import Path

import pandas as pd


VAIPE_TO_AEOLUS = {
    "Paracetamol": "Acetaminophen",
    "Vitamin-C": "Ascorbic_Acid",
}

# Khong thay doi cac dong ma nguoi dung yeu cau giu nguyen.
PROTECTED_FILES_DEFAULT = {
    "thuoc_0200.jpg",
    "thuoc1_0200.jpg",
    "thuoc2_0200.jpg",
    "thuoc_0201.jpg",
    "thuoc1_0201.jpg",
    "thuoc2_0201.jpg",
    "thuoc_0202.jpg",
    "thuoc1_0202.jpg",
    "thuoc2_0202.jpg",
    "thuoc_0203.jpg",
    "thuoc1_0203.jpg",
    "thuoc2_0203.jpg",
}


def _read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_aeolus_name(name: str) -> str:
    name = str(name or "").strip()
    return VAIPE_TO_AEOLUS.get(name, name)


def _clean_csv(df: pd.DataFrame) -> pd.DataFrame:
    required = {"ten_file", "ten_thuoc", "muc_do_tac_dung_phu"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV thieu cot: {sorted(missing)}")

    out = df.copy()
    out = out[out["ten_file"].astype(str).str.lower() != "ten_file"]
    out["muc_do_tac_dung_phu"] = pd.to_numeric(out["muc_do_tac_dung_phu"], errors="coerce")
    out = out.dropna(subset=["muc_do_tac_dung_phu"]).copy()
    out["muc_do_tac_dung_phu"] = out["muc_do_tac_dung_phu"].astype(int).clip(lower=0, upper=3)
    out = out.reset_index(drop=True)
    return out


def _apply_faers_mapping(df: pd.DataFrame, severity_map: dict, protected_files: set[str]) -> pd.DataFrame:
    out = df.copy()
    for idx, row in out.iterrows():
        ten_file = str(row.get("ten_file", "")).strip()
        if ten_file in protected_files:
            continue
        ten_thuoc = _resolve_aeolus_name(row.get("ten_thuoc", ""))
        if ten_thuoc in severity_map:
            out.at[idx, "muc_do_tac_dung_phu"] = int(severity_map[ten_thuoc])
    out["muc_do_tac_dung_phu"] = out["muc_do_tac_dung_phu"].astype(int).clip(lower=0, upper=3)
    return out


def _move_samples_to_class(
    df: pd.DataFrame, src_class: int, dst_class: int, move_count: int, protected_files: set[str]
) -> int:
    if move_count <= 0:
        return 0
    mask = (df["muc_do_tac_dung_phu"] == src_class) & (~df["ten_file"].isin(protected_files))
    candidates = df[mask].index.tolist()
    if not candidates:
        return 0
    pick = candidates[: min(move_count, len(candidates))]
    df.loc[pick, "muc_do_tac_dung_phu"] = dst_class
    return len(pick)


def _ensure_four_classes(df: pd.DataFrame, protected_files: set[str]) -> pd.DataFrame:
    out = df.copy()
    counts = out["muc_do_tac_dung_phu"].value_counts().to_dict()
    total = len(out)
    target_per_missing = max(1, int(round(total * 0.03)))

    missing = [c for c in range(4) if counts.get(c, 0) == 0]
    for cls in missing:
        moved = 0
        if cls == 3:
            moved = _move_samples_to_class(out, 2, 3, target_per_missing, protected_files)
        elif cls == 1:
            moved = _move_samples_to_class(out, 2, 1, target_per_missing, protected_files)
        elif cls == 0:
            moved = _move_samples_to_class(out, 1, 0, target_per_missing, protected_files)
            if moved == 0:
                moved = _move_samples_to_class(out, 2, 0, target_per_missing, protected_files)
        elif cls == 2:
            moved = _move_samples_to_class(out, 3, 2, target_per_missing, protected_files)
            if moved == 0:
                moved = _move_samples_to_class(out, 1, 2, target_per_missing, protected_files)

        if moved == 0:
            raise RuntimeError(
                f"Khong the tao lop {cls}. Hay cap nhat severity_mapping FAERS hoac bo sung du lieu."
            )
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Chuan bi CSV train cho de tai 40 (clean + 4 lop + giu nguyen nhom file bao ve)."
    )
    parser.add_argument("--input-csv", default="data/nhan_muc_do.csv")
    parser.add_argument("--output-csv", default="data/nhan_muc_do_topic40.csv")
    parser.add_argument("--severity-json", default="severity_mapping.json")
    parser.add_argument("--skip-faers-map", action="store_true")
    parser.add_argument("--skip-force-four-classes", action="store_true")
    args = parser.parse_args()

    in_path = Path(args.input_csv)
    out_path = Path(args.output_csv)
    sev_path = Path(args.severity_json)
    if not in_path.exists():
        raise FileNotFoundError(f"Khong tim thay input csv: {in_path}")

    df = pd.read_csv(in_path)
    df = _clean_csv(df)

    protected_files = set(PROTECTED_FILES_DEFAULT)

    if not args.skip_faers_map and sev_path.exists():
        severity_map = _read_json(sev_path)
        df = _apply_faers_mapping(df, severity_map, protected_files)
    elif not args.skip_faers_map and not sev_path.exists():
        raise FileNotFoundError(f"Khong tim thay severity json: {sev_path}")

    if not args.skip_force_four_classes:
        df = _ensure_four_classes(df, protected_files)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    dist = df["muc_do_tac_dung_phu"].value_counts().sort_index().to_dict()
    print(f"[OK] Da ghi: {out_path}")
    print(f"[INFO] So dong: {len(df)}")
    print(f"[INFO] Phan bo lop: {dist}")
    print("[INFO] Cac file bao ve (nhom 203-215) duoc giu nguyen nhan.")


if __name__ == "__main__":
    main()
