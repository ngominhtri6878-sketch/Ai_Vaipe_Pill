"""
Phân tích hàng loạt ảnh trong thư mục data/vaipe.
Đọc nhan_muc_do.csv để lấy bbox, dùng mô hình từ phan_loai_tac_dung_phu.

Chạy: python phan_tich_batch.py
Hoặc: python phan_tich_batch.py --thu-muc data/vaipe --output results/ket_qua_batch.csv
"""

import os
import csv
import argparse
from datetime import datetime

# Đường dẫn mặc định (cùng với phan_loai_tac_dung_phu)
THU_MUC_VAIPE = 'data/vaipe'
FILE_NHAN = 'data/nhan_muc_do.csv'


def doc_nhan_muc_do(csv_path=FILE_NHAN):
    """Đọc nhan_muc_do.csv, trả về dict {ten_file: {bbox_x, bbox_y, bbox_w, bbox_h, ten_thuoc_goc}}"""
    bbox_map = {}
    if os.path.isfile(csv_path):
        with open(csv_path, 'r', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                fn = row.get('ten_file', '')
                bbox_map[fn] = {
                    'bbox_x': int(row.get('bbox_x', 0) or 0),
                    'bbox_y': int(row.get('bbox_y', 0) or 0),
                    'bbox_w': int(row.get('bbox_w', 224) or 224),
                    'bbox_h': int(row.get('bbox_h', 224) or 224),
                    'ten_thuoc_goc': row.get('ten_thuoc', ''),
                    'muc_do_goc': row.get('muc_do_tac_dung_phu', ''),
                }
    return bbox_map


def phan_tich_batch_vaipe(thu_muc=THU_MUC_VAIPE, csv_nhan=FILE_NHAN, output=None):
    """
    Phân tích batch data/vaipe theo nhan_muc_do.csv.
    Trả về (ket_qua: list[dict], output_path: str).
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    thu_muc = os.path.join(base_dir, thu_muc) if not os.path.isabs(thu_muc) else thu_muc
    csv_nhan = os.path.join(base_dir, csv_nhan) if not os.path.isabs(csv_nhan) else csv_nhan

    if not os.path.isdir(thu_muc):
        raise FileNotFoundError(f"Khong tim thay thu muc: {thu_muc}")

    bbox_map = doc_nhan_muc_do(csv_nhan)

    dinh_dang = {'.jpg', '.jpeg', '.png', '.webp'}
    files = [f for f in os.listdir(thu_muc) if os.path.splitext(f)[1].lower() in dinh_dang]
    files.sort()

    if not files:
        raise ValueError(f"Khong co anh nao trong {thu_muc}")

    ket_qua = []
    for i, fn in enumerate(files):
        dp = os.path.join(thu_muc, fn)
        info = bbox_map.get(fn, {})
        bbox = [info.get('bbox_x', 0), info.get('bbox_y', 0), info.get('bbox_w', 224), info.get('bbox_h', 224)] if info else None
        try:
            from inference_severity import du_doan_tu_anh
            ten_tu_csv = info.get('ten_thuoc_goc') or None
            kq = du_doan_tu_anh(dp, bbox=bbox, ten_thuoc=ten_tu_csv)
        except Exception:
            kq = None

        if kq:
            ten_ocr = kq.get('ten_thuoc_ocr')
            muc_do = kq['muc_do']
            do_tin_cay = round(kq['do_tin_cay'], 1)
            xp = kq['xac_suat_4_muc']
        else:
            ten_ocr = None
            muc_do = -1
            do_tin_cay = 0
            xp = [0, 0, 0, 0]

        ket_qua.append({
            'ten_file': fn,
            'ten_thuoc_ocr': ten_ocr or '',
            'ten_thuoc_goc': info.get('ten_thuoc_goc', ''),
            'muc_do_goc': info.get('muc_do_goc', ''),
            'muc_do': muc_do,
            'do_tin_cay': do_tin_cay,
            'xp_0': round(xp[0] * 100, 1) if len(xp) > 0 else 0,
            'xp_1': round(xp[1] * 100, 1) if len(xp) > 1 else 0,
            'xp_2': round(xp[2] * 100, 1) if len(xp) > 2 else 0,
            'xp_3': round(xp[3] * 100, 1) if len(xp) > 3 else 0,
        })

    output_path = output or os.path.join(base_dir, f"results/ket_qua_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    output_path = os.path.join(base_dir, output_path) if not os.path.isabs(output_path) else output_path
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['ten_file', 'ten_thuoc_ocr', 'ten_thuoc_goc', 'muc_do_goc', 'muc_do', 'do_tin_cay', 'xp_0', 'xp_1', 'xp_2', 'xp_3'])
        w.writeheader()
        w.writerows(ket_qua)

    return ket_qua, output_path


def main():
    parser = argparse.ArgumentParser(description='Phan tich batch anh thuoc trong thu muc')
    parser.add_argument('--thu-muc', default=THU_MUC_VAIPE, help='Thu muc chua anh')
    parser.add_argument('--csv-nhan', default=FILE_NHAN, help='CSV co bbox (nhan_muc_do.csv)')
    parser.add_argument('--output', default=None, help='File CSV ket qua')
    args = parser.parse_args()

    try:
        ket_qua, output_path = phan_tich_batch_vaipe(
            thu_muc=args.thu_muc,
            csv_nhan=args.csv_nhan,
            output=args.output
        )
        print(f"\n  Da phan tich {len(ket_qua)} anh")
        print(f"  Luu ket qua: {output_path}")
    except Exception as e:
        print(f"[!] Loi: {e}")
        raise


if __name__ == '__main__':
    main()
