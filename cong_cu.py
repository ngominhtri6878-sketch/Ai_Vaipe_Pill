

import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


def thiet_lap_seed(seed=42):
    """Thiết lập seed để tái tạo kết quả"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"  [✓] Đã thiết lập seed = {seed}")


def tao_thu_muc_ket_qua(thu_muc_goc, ten_thi_nghiem):
    """Tạo cấu trúc thư mục kết quả"""
    duong_dan = os.path.join(thu_muc_goc, ten_thi_nghiem)
    os.makedirs(duong_dan, exist_ok=True)
    os.makedirs(os.path.join(duong_dan, 'tensorboard'), exist_ok=True)
    os.makedirs(os.path.join(duong_dan, 'bieu_do'), exist_ok=True)
    print(f"  [✓] Thư mục kết quả: {duong_dan}")
    return duong_dan


def luu_ket_qua(ket_qua, duong_dan_file):
    """Lưu kết quả ra file JSON với encoding UTF-8"""
    with open(duong_dan_file, 'w', encoding='utf-8') as f:
        json.dump(ket_qua, f, ensure_ascii=False, indent=2)
    print(f"  [✓] Đã lưu kết quả: {duong_dan_file}")


def ve_bieu_do_ket_qua(ket_qua, thu_muc, ten_muc_do):
    """
    Vẽ tổng hợp biểu đồ đánh giá:
    - Precision / Recall / F1 theo từng lớp
    - Phân phối xác suất dự đoán
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(ten_muc_do))
    do_rong = 0.25

    bars1 = ax.bar(x - do_rong, ket_qua['precision'], do_rong,
                   label='Precision', color='#4C72B0', alpha=0.85)
    bars2 = ax.bar(x,            ket_qua['recall'],   do_rong,
                   label='Recall',    color='#DD8452', alpha=0.85)
    bars3 = ax.bar(x + do_rong, ket_qua['f1'],        do_rong,
                   label='F1-Score',  color='#55A868', alpha=0.85)

    # Thêm giá trị lên đỉnh cột
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            chieu_cao = bar.get_height()
            ax.annotate(f'{chieu_cao:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, chieu_cao),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8)

    ax.set_title(f'Kết quả Phân loại - Accuracy: {ket_qua["accuracy"]:.4f} | '
                 f'Macro F1: {ket_qua["macro_f1"]:.4f}', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(ten_muc_do)
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(thu_muc, 'ket_qua_phan_loai.png'), dpi=150)
    plt.close()
    print(f"  [✓] Đã lưu biểu đồ kết quả")
