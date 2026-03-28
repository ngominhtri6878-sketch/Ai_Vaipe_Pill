"""
Script xây dựng severity_mapping.json từ dữ liệu AEOLUS (FAERS/LAERS).

Đọc các file TSV:
- standard_drug_outcome_count.tsv: tần suất drug-outcome
- concept.tsv: dịch Drug Concept ID / Outcome Concept ID thành tên thuốc, tên tác dụng phụ
  (theo README AEOLUS - bảng concept OHDSI v5.0)

Phân loại mức độ rủi ro dựa trên thống kê thực tế.
"""

import os
import json
import re
import pandas as pd
from collections import defaultdict


# Đường dẫn mặc định tới AEOLUS data
AEOLUS_DIR = r"d:\DOWNLOAD\doi_10_5061_dryad_8q0s4__v20170408\aeolus_v1"


def load_concept(aeolus_dir: str) -> dict:
    """Đọc concept.tsv và trả về mapping concept_id -> concept_name."""
    path = os.path.join(aeolus_dir, "concept.tsv")
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=[
            "concept_id",
            "concept_name",
            "domain_id",
            "vocabulary_id",
            "concept_class_id",
            "standard_concept",
            "concept_code",
            "valid_start_date",
            "valid_end_date",
            "invalid_reason",
        ],
        dtype={"concept_id": "Int64", "concept_name": str},
        on_bad_lines="skip",
        low_memory=False,
    )
    # Xử lý concept_id có thể là float do NaN
    df["concept_id"] = pd.to_numeric(df["concept_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["concept_id"])
    return dict(zip(df["concept_id"].astype(int), df["concept_name"].astype(str)))


def build_critical_outcome_ids(concept: dict) -> set:
    """
    Tập outcome mức rất nặng (Mức 3):
    - Tu vong (Death)
    - De doa tinh mang (Life-threatening)
    """
    critical_keywords = [
        r"(?i)^death$",
        r"(?i)life-threatening",
    ]
    critical_ids = set()
    for cid, name in concept.items():
        if not isinstance(name, str):
            continue
        for kw in critical_keywords:
            if re.search(kw, name):
                critical_ids.add(int(cid))
                break

    critical_snomed = {
        4306655,   # Death
        40483553,  # Life-threatening
    }
    return critical_ids, critical_snomed


def build_severe_outcome_ids(concept: dict) -> set:
    """
    Xây dựng tập hợp concept_id (và SNOMED code) tương ứng với tác dụng phụ NGHIÊM TRỌNG:
    - Sốc phản vệ (Anaphylaxis)
    - Suy tim (Heart failure)
    - Cac bien chung nghiem trong khac (khong gom Death/LT)
    """
    severe_keywords = [
        r"(?i)anaphylax",
        r"(?i)heart failure",
        r"(?i)congestive heart",
        r"(?i)cardiac arrest",
        r"(?i)respiratory failure",
        r"(?i)shock",
        r"(?i)renal failure",
        r"(?i)hepatic failure",
        r"(?i)overdose",
    ]
    severe_ids = set()
    for cid, name in concept.items():
        if not isinstance(name, str):
            continue
        for kw in severe_keywords:
            if re.search(kw, name):
                severe_ids.add(int(cid))
                break

    # SNOMED codes cố định từ FAERS outcome category
    severe_snomed = {
        39579001,  # Anaphylaxis
        84114007,  # Heart failure
        42343007,  # Congestive heart failure
        85232009,  # Left heart failure
        56675007,  # Acute heart failure
        48447003,  # Chronic heart failure
        417996009,  # Systolic heart failure
        418304008,  # Diastolic heart failure
    }
    return severe_ids, severe_snomed


def build_mild_outcome_ids(concept: dict) -> set:
    """
    Xây dựng tập hợp concept_id tương ứng với tác dụng phụ NHẸ:
    - Buồn nôn (Nausea)
    - Chóng mặt (Dizziness)
    """
    mild_keywords = [
        r"(?i)^nausea$",
        r"(?i)nausea and vomiting",
        r"(?i)^dizziness$",
        r"(?i)dizziness and giddiness",
        r"(?i)headache",
        r"(?i)fatigue",
        r"(?i)diarrhea",
    ]
    mild_ids = set()
    for cid, name in concept.items():
        if not isinstance(name, str):
            continue
        for kw in mild_keywords:
            if re.search(kw, name):
                mild_ids.add(int(cid))
                break
    return mild_ids


def build_hospitalization_outcome_ids(concept: dict) -> set:
    """Tác dụng phụ cần nhập viện (can thiệp y tế) - Mức 1."""
    hosp_snomed = {8715}  # Hospital admission
    hosp_ids = set()
    for cid, name in concept.items():
        if not isinstance(name, str):
            continue
        if re.search(r"(?i)hospital", name) or re.search(r"(?i)admission", name):
            hosp_ids.add(int(cid))
    return hosp_ids, hosp_snomed


def load_drug_outcome_count(aeolus_dir: str) -> pd.DataFrame:
    """Đọc standard_drug_outcome_count.tsv."""
    path = os.path.join(aeolus_dir, "standard_drug_outcome_count.tsv")
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=[
            "drug_concept_id",
            "outcome_concept_id",
            "drug_outcome_pair_count",
            "snomed_outcome_concept_id",
        ],
        dtype={"drug_outcome_pair_count": "Int64"},
        on_bad_lines="skip",
        low_memory=False,
    )
    # Chuyển đổi kiểu dữ liệu
    for col in ["drug_concept_id", "outcome_concept_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["snomed_outcome_concept_id"] = pd.to_numeric(
        df["snomed_outcome_concept_id"], errors="coerce"
    )
    df = df.dropna(subset=["drug_concept_id", "outcome_concept_id"])
    df["drug_outcome_pair_count"] = df["drug_outcome_pair_count"].fillna(0).astype(int)
    return df


def is_severe_outcome(
    outcome_id,
    snomed_id,
    severe_ids: set,
    severe_snomed: set,
) -> bool:
    """Kiểm tra outcome có phải nghiêm trọng không."""
    if pd.notna(snomed_id) and int(snomed_id) in severe_snomed:
        return True
    if pd.notna(outcome_id) and int(outcome_id) in severe_ids:
        return True
    return False


def is_mild_outcome(outcome_id, mild_ids: set) -> bool:
    """Kiểm tra outcome có phải nhẹ không."""
    if pd.notna(outcome_id) and int(outcome_id) in mild_ids:
        return True
    return False


def is_hospitalization_outcome(
    outcome_id, snomed_id, hosp_ids: set, hosp_snomed: set
) -> bool:
    """Kiểm tra outcome có phải nhập viện không."""
    if pd.notna(snomed_id) and int(snomed_id) in hosp_snomed:
        return True
    if pd.notna(outcome_id) and int(outcome_id) in hosp_ids:
        return True
    return False


def classify_drug_severity(
    total_count: int,
    critical_count: int,
    severe_count: int,
    hosp_count: int,
    mild_count: int,
) -> int:
    """
    Phân loại mức độ rủi ro dựa trên thống kê:
    - Mức 0 (Nhẹ): Chủ yếu tác dụng phụ nhẹ
    - Mức 1 (Trung bình): Có chỉ dấu nhập viện/can thiệp y tế
    - Mức 2 (Nặng): Có biến chứng nặng không tử vong
    - Mức 3 (Tử vong): Có Death/Life-threatening
    """
    if total_count <= 0:
        return 0

    critical_rate = critical_count / total_count * 100
    severe_rate = severe_count / total_count * 100
    hosp_rate = hosp_count / total_count * 100
    mild_ratio = mild_count / total_count if total_count > 0 else 0

    # Mức 3: Death/Life-threatening
    if critical_count > 0 or critical_rate > 0.5:
        return 3

    # Mức 2: Biến chứng nặng (khong gom tu vong)
    if severe_count > 0 or severe_rate > 5:
        return 2

    # Mức 1: Tỷ lệ nhập viện 1% - 5%
    if hosp_rate >= 1:
        return 1

    # Mức 0: Chủ yếu nhẹ
    if mild_ratio > 0.5 or (critical_rate < 0.1 and severe_rate < 1 and hosp_rate < 1):
        return 0

    # Mặc định: tỷ lệ nhập viện < 1% -> nhẹ
    if hosp_rate < 1:
        return 0

    return 1


def sanitize_drug_name(name: str) -> str:
    """Chuẩn hóa tên thuốc cho VAIPE (thay khoảng trắng bằng _, loại bỏ ký tự đặc biệt)."""
    if not name or pd.isna(name):
        return "Unknown"
    s = re.sub(r"[^\w\s\-]", "", str(name))
    s = re.sub(r"\s+", "_", s.strip())
    return s if s else "Unknown"


def build_severity_dict(
    aeolus_dir: str = AEOLUS_DIR,
    output_path: str = "severity_mapping.json",
    vaipe_alias: dict | None = None,
):
    """
    Hàm chính: đọc dữ liệu AEOLUS, tính toán mức độ rủi ro, xuất severity_mapping.json.

    Args:
        aeolus_dir: Thư mục chứa các file TSV AEOLUS
        output_path: Đường dẫn file JSON đầu ra
        vaipe_alias: Dict ánh xạ tên AEOLUS -> tên VAIPE (vd: {"Acetaminophen": "Paracetamol"})
    """
    print("Loading concept...")
    concept = load_concept(aeolus_dir)
    print(f"  Loaded {len(concept)} concepts.")

    print("Building severe/mild outcome sets...")
    critical_ids, critical_snomed = build_critical_outcome_ids(concept)
    severe_ids, severe_snomed = build_severe_outcome_ids(concept)
    mild_ids = build_mild_outcome_ids(concept)
    hosp_ids, hosp_snomed = build_hospitalization_outcome_ids(concept)
    print(f"  Critical: {len(critical_ids)} concepts, {len(critical_snomed)} SNOMED")
    print(f"  Severe: {len(severe_ids)} concepts, {len(severe_snomed)} SNOMED")
    print(f"  Mild: {len(mild_ids)} concepts")

    print("Loading standard_drug_outcome_count...")
    df = load_drug_outcome_count(aeolus_dir)
    print(f"  Loaded {len(df)} drug-outcome rows.")

    # Tổng hợp theo drug
    drug_stats = defaultdict(
        lambda: {"total": 0, "critical": 0, "severe": 0, "hosp": 0, "mild": 0}
    )

    for _, row in df.iterrows():
        drug_id = int(row["drug_concept_id"])
        outcome_id = row["outcome_concept_id"]
        snomed_id = row["snomed_outcome_concept_id"]
        count = int(row["drug_outcome_pair_count"])

        drug_stats[drug_id]["total"] += count

        if is_severe_outcome(outcome_id, snomed_id, critical_ids, critical_snomed):
            drug_stats[drug_id]["critical"] += count
        elif is_severe_outcome(outcome_id, snomed_id, severe_ids, severe_snomed):
            drug_stats[drug_id]["severe"] += count
        elif is_hospitalization_outcome(
            outcome_id, snomed_id, hosp_ids, hosp_snomed
        ):
            drug_stats[drug_id]["hosp"] += count
        elif is_mild_outcome(outcome_id, mild_ids):
            drug_stats[drug_id]["mild"] += count

    # Phân loại và xuất
    severity_mapping = {}
    for drug_id, stats in drug_stats.items():
        level = classify_drug_severity(
            stats["total"],
            stats["critical"],
            stats["severe"],
            stats["hosp"],
            stats["mild"],
        )
        drug_name = concept.get(drug_id, f"Unknown_{drug_id}")
        safe_name = sanitize_drug_name(drug_name)
        # Áp dụng alias VAIPE nếu có
        if vaipe_alias and safe_name in vaipe_alias:
            safe_name = vaipe_alias[safe_name]
        # Nếu trùng tên (nhiều formulation), lấy mức độ cao hơn
        if safe_name in severity_mapping:
            severity_mapping[safe_name] = max(severity_mapping[safe_name], level)
        else:
            severity_mapping[safe_name] = level

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(severity_mapping, f, indent=4, ensure_ascii=False)

    print(f"\nCreated successfully: {output_path}")
    print(f"  Total drugs: {len(severity_mapping)}")
    level_counts = defaultdict(int)
    for v in severity_mapping.values():
        level_counts[v] += 1
    for lev in sorted(level_counts.keys()):
        print(f"  Level {lev}: {level_counts[lev]} drugs")


if __name__ == "__main__":
    # Tùy chọn: ánh xạ tên AEOLUS sang tên VAIPE
    # vaipe_alias = {"Acetaminophen": "Paracetamol", "Ascorbic_Acid": "Vitamin-C"}
    build_severity_dict()  # vaipe_alias=vaipe_alias nếu cần
