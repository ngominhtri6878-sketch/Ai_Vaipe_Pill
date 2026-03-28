"""
Module inference:
1) Nhận diện tên thuốc từ ảnh (manual/filename map/OCR/gallery HSV)
2) Suy ra mức độ tác dụng phụ bằng cách trộn xác suất model + prior theo tên thuốc
"""

import os
import re
import cv2
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms as transforms

_mo_hinh = None
_bien_doi = None
_ten_muc_do = ["Nhẹ (Grade 1)", "Trung bình (Grade 2)", "Nặng (Grade 3)", "Tử vong (Grade 4)"]

_gallery_cache = None
_severity_prior = None
_filename_to_label = None
_canonical_to_label = None

_OCR_MAP = {
    "amoxicillin": "Amoxicillin",
    "paracetamol": "Paracetamol",
    "acetaminophen": "Paracetamol",
    "metformin": "Metformin",
    "ibuprofen": "Ibuprofen",
    "aspirin": "Aspirin",
    "warfarin": "Warfarin",
    "ampicillin": "Ampicillin",
    "penicillin": "Penicillin",
    "panadol": "Paracetamol",
}


def _safe_int(v, default=0):
    try:
        return int(float(v))
    except Exception:
        return default


def _normalize_drug_name(name: str) -> str:
    if not name:
        return ""
    s = str(name).lower().strip()
    s = re.sub(r"\b\d+(\.\d+)?\s*(mg|mcg|g|ml)\b", " ", s)
    s = re.sub(r"\b(tablet|capsule|capsules|cap|tab|bp|usp|sr|er|extra)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _cosine_np(a, b):
    an = np.linalg.norm(a) + 1e-8
    bn = np.linalg.norm(b) + 1e-8
    return float(np.dot(a, b) / (an * bn))


def _trich_xuat_histogram_mau(anh_pil):
    anh_np = np.array(anh_pil.resize((64, 64)))
    anh_hsv = cv2.cvtColor(anh_np, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([anh_hsv], [0], None, [64], [0, 180]).flatten()
    hist_s = cv2.calcHist([anh_hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([anh_hsv], [2], None, [32], [0, 256]).flatten()
    for h in (hist_h, hist_s, hist_v):
        h /= (h.sum() + 1e-8)
    return torch.tensor(np.concatenate([hist_h, hist_s, hist_v]), dtype=torch.float32)


def _crop_pil_from_bbox(img_pil, x, y, w, h):
    w_img, h_img = img_pil.size
    x = max(0, _safe_int(x, 0))
    y = max(0, _safe_int(y, 0))
    w = max(1, _safe_int(w, w_img))
    h = max(1, _safe_int(h, h_img))
    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)
    if x2 <= x or y2 <= y:
        return img_pil
    pad = int(min(w, h) * 0.05)
    x = max(0, x - pad)
    y = max(0, y - pad)
    x2 = min(w_img, x2 + pad)
    y2 = min(h_img, y2 + pad)
    return img_pil.crop((x, y, x2, y2))


def _load_label_dataframe():
    """
    Đọc nhãn từ data/nhan_muc_do.csv.
    Nếu có data/vaipe/nhan_muc_do_mau.csv thì merge thêm.
    """
    root = os.path.dirname(__file__)
    paths = [
        os.path.join(root, "data", "nhan_muc_do.csv"),
        os.path.join(root, "data", "vaipe", "nhan_muc_do_mau.csv"),
    ]
    frames = []
    for p in paths:
        if os.path.isfile(p):
            try:
                df = pd.read_csv(p)
                frames.append(df)
            except Exception:
                continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    # Xử lý file bị chèn thêm header ở giữa
    if "ten_file" in df.columns:
        df = df[df["ten_file"].astype(str).str.lower() != "ten_file"]
    # Loại trùng, ưu tiên bản xuất hiện sau (nhãn mới hơn)
    if "ten_file" in df.columns:
        df = df.drop_duplicates(subset=["ten_file"], keep="last").reset_index(drop=True)
    return df


def _load_gallery_and_priors():
    global _gallery_cache, _severity_prior, _filename_to_label, _canonical_to_label
    if all(v is not None for v in (_gallery_cache, _severity_prior, _filename_to_label, _canonical_to_label)):
        return

    _gallery_cache = {}
    _severity_prior = {}
    _filename_to_label = {}
    _canonical_to_label = {}

    df = _load_label_dataframe()
    if df is None:
        return
    img_root = os.path.join(os.path.dirname(__file__), "data", "vaipe")

    for _, row in df.iterrows():
        ten_file = str(row.get("ten_file", "")).strip()
        ten_thuoc = str(row.get("ten_thuoc", "")).strip()
        muc = max(0, min(3, _safe_int(row.get("muc_do_tac_dung_phu", 1), 1)))
        if ten_file and ten_thuoc:
            _filename_to_label[ten_file] = ten_thuoc
            _severity_prior.setdefault(ten_thuoc, np.zeros(4, dtype=np.float32))[muc] += 1

    for k, v in list(_severity_prior.items()):
        s = float(v.sum())
        if s > 0:
            _severity_prior[k] = (v / s).astype(np.float32)
            can = _normalize_drug_name(k)
            if can and can not in _canonical_to_label:
                _canonical_to_label[can] = k

    feats_by_label = {}
    has_bbox = {"bbox_x", "bbox_y", "bbox_w", "bbox_h"}.issubset(set(df.columns))
    for _, row in df.iterrows():
        ten_file = str(row.get("ten_file", "")).strip()
        ten_thuoc = str(row.get("ten_thuoc", "")).strip()
        if not ten_file or not ten_thuoc:
            continue
        img_path = os.path.join(img_root, ten_file)
        if not os.path.isfile(img_path):
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            if has_bbox:
                img = _crop_pil_from_bbox(
                    img,
                    row.get("bbox_x", 0),
                    row.get("bbox_y", 0),
                    row.get("bbox_w", img.width),
                    row.get("bbox_h", img.height),
                )
            f = _trich_xuat_histogram_mau(img).numpy().astype(np.float32)
            feats_by_label.setdefault(ten_thuoc, []).append(f)
        except Exception:
            continue

    for lb, feats in feats_by_label.items():
        _gallery_cache[lb] = np.stack(feats, axis=0).mean(axis=0)


def _map_to_known_label(raw_name: str):
    _load_gallery_and_priors()
    if not raw_name:
        return None
    if raw_name in _severity_prior:
        return raw_name
    can = _normalize_drug_name(raw_name)
    if can in _canonical_to_label:
        return _canonical_to_label[can]
    for c, lb in _canonical_to_label.items():
        if can and (can in c or c in can):
            return lb
    return raw_name


def _doc_text_ocr(duong_dan_anh):
    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        result = reader.readtext(duong_dan_anh)
        return " ".join([r[1] for r in result])
    except Exception:
        pass
    try:
        import pytesseract

        img = Image.open(duong_dan_anh).convert("RGB")
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


def _nhan_dien_ten_thuoc_ocr(duong_dan_anh):
    txt = _doc_text_ocr(duong_dan_anh)
    if not txt:
        return None
    t = txt.lower()
    for k, v in _OCR_MAP.items():
        if k in t:
            return v
    if "vitamin" in t:
        return "Vitamin-C"
    return None


def _nhan_dien_ten_thuoc_tu_anh(duong_dan_anh, anh_crop_pil=None):
    _load_gallery_and_priors()
    base = os.path.basename(duong_dan_anh)
    if base in _filename_to_label:
        return _filename_to_label[base], 1.0, "filename_map"
    # upload file hay có prefix uuid_
    for ten_file, ten_thuoc in _filename_to_label.items():
        if base.endswith("_" + ten_file):
            return ten_thuoc, 1.0, "filename_map"
    if not _gallery_cache:
        return None, 0.0, "none"

    try:
        img = anh_crop_pil if anh_crop_pil is not None else Image.open(duong_dan_anh).convert("RGB")
        q = _trich_xuat_histogram_mau(img).numpy().astype(np.float32)
        best_name, best_score = None, -1.0
        for name, proto in _gallery_cache.items():
            s = _cosine_np(q, proto)
            if s > best_score:
                best_name, best_score = name, s
        if best_score >= 0.20:
            return best_name, float(best_score), "hist_gallery"
    except Exception:
        pass
    return None, 0.0, "none"


def _load_mo_hinh(duong_dan_mo_hinh, cau_hinh):
    global _mo_hinh, _bien_doi
    from mang_phan_loai import MangPhanLoaiTacDungPhu

    _bien_doi = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    mo_hinh = MangPhanLoaiTacDungPhu(
        kien_truc=cau_hinh.get("kien_truc", "resnet50"),
        so_lop=cau_hinh.get("so_lop_phan_loai", cau_hinh.get("so_lop", 4)),
        luong_bsung=cau_hinh.get("luong_bsung", "mau_sac"),
        co_che_hop_nhat=cau_hinh.get("co_che_hop_nhat", "trung_gian"),
        ti_le_dropout=cau_hinh.get("ti_le_dropout", 0.5),
    )
    state = torch.load(duong_dan_mo_hinh, map_location="cpu")
    if isinstance(state, dict) and "mo_hinh" in state:
        mo_hinh.load_state_dict(state["mo_hinh"])
    elif isinstance(state, dict) and "model" in state:
        mo_hinh.load_state_dict(state["model"])
    else:
        mo_hinh.load_state_dict(state)
    mo_hinh.eval()
    _mo_hinh = mo_hinh


def du_doan_tu_anh(duong_dan_anh, duong_dan_mo_hinh=None, duong_dan_cau_hinh=None, bbox=None, ten_thuoc=None):
    global _mo_hinh, _bien_doi

    if duong_dan_mo_hinh is None:
        thu_muc = os.path.join(os.path.dirname(__file__), "results")
        for name in sorted(os.listdir(thu_muc) or [], reverse=True):
            pth = os.path.join(thu_muc, name, "mo_hinh_tot_nhat.pth")
            if os.path.isfile(pth):
                duong_dan_mo_hinh = pth
                if duong_dan_cau_hinh is None:
                    duong_dan_cau_hinh = os.path.join(thu_muc, name, "cau_hinh.json")
                break
    if duong_dan_mo_hinh is None or not os.path.isfile(duong_dan_mo_hinh):
        return None

    cau_hinh = {}
    if duong_dan_cau_hinh and os.path.isfile(duong_dan_cau_hinh):
        with open(duong_dan_cau_hinh, "r", encoding="utf-8") as f:
            cau_hinh = json.load(f)
    if _mo_hinh is None:
        _load_mo_hinh(duong_dan_mo_hinh, cau_hinh)

    img = Image.open(duong_dan_anh).convert("RGB")
    if bbox and len(bbox) >= 4:
        img = _crop_pil_from_bbox(img, bbox[0], bbox[1], bbox[2], bbox[3])

    img_tensor = _bien_doi(img).unsqueeze(0)
    extra = _trich_xuat_histogram_mau(img).unsqueeze(0)

    with torch.no_grad():
        logits = _mo_hinh(img_tensor, extra)
        probs = torch.softmax(logits, dim=1).squeeze().numpy()

    # (A) Nhận dạng tên thuốc
    ten_gallery, score_gallery, source = _nhan_dien_ten_thuoc_tu_anh(duong_dan_anh, anh_crop_pil=img)
    if ten_thuoc:
        ten_du_doan = _map_to_known_label(ten_thuoc)
        source = "manual"
        score_gallery = 1.0
    else:
        # ưu tiên OCR khi ảnh hộp có chữ rõ
        ten_ocr = _nhan_dien_ten_thuoc_ocr(duong_dan_anh)
        if ten_ocr:
            ten_du_doan = _map_to_known_label(ten_ocr)
            source = "ocr"
        else:
            ten_du_doan = _map_to_known_label(ten_gallery) if ten_gallery else None

    # (B) Trộn prior mức độ theo tên thuốc
    probs_final = probs.copy()
    _load_gallery_and_priors()
    if ten_du_doan and ten_du_doan in _severity_prior:
        prior = _severity_prior[ten_du_doan]
        if source == "manual":
            alpha = 0.45
        elif source == "filename_map":
            alpha = 0.50
        elif source == "ocr":
            alpha = 0.35
        elif source == "hist_gallery":
            alpha = 0.35 if score_gallery >= 0.45 else 0.20
        else:
            alpha = 0.15
        probs_final = (1.0 - alpha) * probs + alpha * prior
        probs_final = probs_final / (probs_final.sum() + 1e-8)

    muc_do = int(np.argmax(probs_final))
    return {
        "muc_do": muc_do,
        "ten_muc_do": _ten_muc_do[muc_do],
        "xac_suat_4_muc": probs_final.tolist(),
        "do_tin_cay": float(probs_final[muc_do]) * 100,
        "ten_thuoc_ocr": ten_du_doan,
        "ten_thuoc_gallery": ten_gallery,
        "diem_tuong_tu_gallery": float(score_gallery),
        "nguon_nhan_dang": source,
    }
