

import os
import sys
import inspect
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from datetime import datetime

# Đường dẫn tương đối CLI được tính theo thư mục chứa script (ổn định khi CWD khác D:\files).
_GOC_DU_AN = Path(__file__).resolve().parent


def chuan_hoa_duong_dan(duong_dan: str) -> str:
    if not duong_dan:
        return duong_dan
    p = Path(duong_dan)
    if p.is_absolute():
        return str(p.resolve())
    return str((_GOC_DU_AN / p).resolve())

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

# Import các module nội bộ
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bo_du_lieu_vaipe import BoDuLieuVAIPE
from mang_phan_loai import MangPhanLoaiTacDungPhu
from huan_luyen import HuanLuyenVaPhanLoai
from cong_cu import (
    thiet_lap_seed,
    tao_thu_muc_ket_qua,
    luu_ket_qua,
    ve_bieu_do_ket_qua
)


def phan_tich_tham_so():
    """Phân tích các tham số đầu vào từ command line"""
    parser = argparse.ArgumentParser(
        description='Phân loại mức độ nặng tác dụng phụ thuốc bằng Deep Learning'
    )

    # ── Đường dẫn dữ liệu ──
    parser.add_argument('--duong-dan-du-lieu', type=str,
                        default='data/vaipe',
                        help='Đường dẫn đến thư mục dữ liệu VAIPE')
    parser.add_argument('--duong-dan-nhan', type=str,
                        default='data/nhan_muc_do.csv',
                        help='File CSV chứa nhãn mức độ tác dụng phụ từ FAERS')
    parser.add_argument('--thu-muc-anh-pill-base-x', type=str, default=None,
                        help='Huấn luyện trên ảnh trong thư mục này (vd data/cg_imif/Pill_Base_X/train); '
                             'nhãn lấy theo phân phối CSV. Tự tắt crop bbox — giống ảnh upload web.')
    parser.add_argument('--duong-dan-ket-qua', type=str,
                        default='results',
                        help='Thư mục lưu kết quả')
    parser.add_argument('--giai-han-mau-train', type=int, default=0,
                        help='Tối đa số mẫu tập train sau split (0 = không giới hạn). Demo ~5 phút: 1024–2048.')
    parser.add_argument('--giai-han-mau-val', type=int, default=0,
                        help='Tối đa số mẫu val (0 = không giới hạn). Demo: 256–512.')
    parser.add_argument('--giai-han-mau-test', type=int, default=0,
                        help='Tối đa số mẫu test (0 = không giới hạn). Demo: 512.')

    # ── Cấu hình mô hình ──
    parser.add_argument('--kien-truc', type=str,
                        default='resnet50',
                        choices=['resnet50', 'resnet101', 'efficientnet_b0', 'vgg16'],
                        help='Kiến trúc mạng backbone')
    parser.add_argument('--so-lop-phan-loai', type=int,
                        default=4,
                        help='Số lớp phân loại (mức độ tác dụng phụ)')
    parser.add_argument('--su-dung-bbox', action='store_true', default=True,
                        help='Sử dụng bounding box để crop ảnh thuốc')

    # ── Cấu hình huấn luyện ──
    parser.add_argument('--so-epoch', type=int, default=100,
                        help='Số epoch huấn luyện')
    parser.add_argument('--kien-nhan-dung-som', type=int, default=10,
                        help='Số epoch không cải thiện trước khi early stopping')
    parser.add_argument('--kich-thuoc-batch', type=int, default=32,
                        help='Kích thước batch')
    parser.add_argument('--ty-le-hoc', type=float, default=1e-4,
                        help='Tốc độ học (learning rate)')
    parser.add_argument('--trong-so-suy-giam', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--ti-le-dropout', type=float, default=0.5,
                        help='Tỉ lệ dropout')

    # ── Xử lý mất cân bằng lớp ──
    parser.add_argument('--xu-ly-mat-can-bang', type=str,
                        default='focal_loss',
                        choices=['focal_loss', 'class_weight', 'oversampling', 'smote'],
                        help='Phương pháp xử lý mất cân bằng lớp')
    parser.add_argument('--focal-alpha', type=float, default=0.25,
                        help='Alpha cho Focal Loss')
    parser.add_argument('--focal-gamma', type=float, default=2.0,
                        help='Gamma cho Focal Loss')

    # ── Cấu hình luồng thông tin bổ sung (kế thừa từ CG-IMIF) ──
    parser.add_argument('--luong-bsung', type=str,
                        default='mau_sac',
                        choices=['mau_sac', 'bien', 'ket_hop', 'khong'],
                        help='Luồng thông tin bổ sung: mau_sac=histogram màu, bien=edge')
    parser.add_argument('--co-che-hop-nhat', type=str,
                        default='trung_gian',
                        choices=['som', 'trung_gian', 'muon'],
                        help='Cơ chế hợp nhất: som=early, trung_gian=intermediate, muon=late')

    # ── Cấu hình khác ──
    parser.add_argument('--gpu', type=int, default=0,
                        help='Chỉ số GPU sử dụng (-1 = CPU)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed ngẫu nhiên để tái tạo kết quả')
    parser.add_argument('--so-worker', type=int, default=None,
                        help='Số worker DataLoader (mặc định: 0 trên Windows, 4 trên Linux/macOS)')
    parser.add_argument('--ten-thi-nghiem', type=str,
                        default=f'thi_nghiem_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
                        help='Tên thí nghiệm')
    parser.add_argument('--chi-danh-gia', action='store_true',
                        help='Chỉ đánh giá, không huấn luyện')
    parser.add_argument('--mo-hinh-da-luu', type=str, default=None,
                        help='Đường dẫn đến mô hình đã lưu (dùng khi đánh giá)')

    args = parser.parse_args()
    if args.so_worker is None:
        args.so_worker = 0 if sys.platform == "win32" else 4
    return args


def kiem_tra_cau_hinh(tham_so):
    """Kiểm tra và in cấu hình trước khi chạy"""
    print("=" * 70)
    print("  PHÂN LOẠI MỨC ĐỘ NẶNG TÁC DỤNG PHỤ THUỐC - CẤU HÌNH THÍ NGHIỆM")
    print("=" * 70)
    print(f"  Tên thí nghiệm     : {tham_so.ten_thi_nghiem}")
    print(f"  Kiến trúc mô hình  : {tham_so.kien_truc}")
    print(f"  Số lớp phân loại   : {tham_so.so_lop_phan_loai}")
    print(f"  Luồng bổ sung      : {tham_so.luong_bsung}")
    print(f"  Cơ chế hợp nhất    : {tham_so.co_che_hop_nhat}")
    print(f"  Xử lý mất cân bằng: {tham_so.xu_ly_mat_can_bang}")
    print(f"  Số epoch           : {tham_so.so_epoch}")
    print(f"  Kiên nhẫn dừng sớm : {tham_so.kien_nhan_dung_som}")
    print(f"  Kích thước batch   : {tham_so.kich_thuoc_batch}")
    print(f"  Tốc độ học         : {tham_so.ty_le_hoc}")
    print(f"  Sử dụng bbox       : {tham_so.su_dung_bbox}")
    if getattr(tham_so, 'thu_muc_anh_pill_base_x', None):
        print(f"  Ảnh Pill_Base_X    : {tham_so.thu_muc_anh_pill_base_x}")
    if getattr(tham_so, "giai_han_mau_train", 0) or getattr(tham_so, "giai_han_mau_val", 0) or getattr(
        tham_so, "giai_han_mau_test", 0
    ):
        print(
            f"  Giới hạn mẫu demo : train≤{tham_so.giai_han_mau_train or '∞'} "
            f"val≤{tham_so.giai_han_mau_val or '∞'} test≤{tham_so.giai_han_mau_test or '∞'}"
        )
    print(f"  GPU                : {'CPU' if tham_so.gpu == -1 else f'GPU {tham_so.gpu}'}")
    print(f"  DataLoader workers : {tham_so.so_worker}")
    print("=" * 70)


def thiet_lap_thiet_bi(gpu_id):
    """Thiết lập thiết bị tính toán (GPU/CPU)"""
    if gpu_id >= 0 and torch.cuda.is_available():
        thiet_bi = torch.device(f"cuda:{gpu_id}")
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = True
        print(f"[✓] Sử dụng GPU: {torch.cuda.get_device_name(gpu_id)}")
        print(f"    Bộ nhớ GPU  : {torch.cuda.get_device_properties(gpu_id).total_memory / 1e9:.1f} GB")
    else:
        thiet_bi = torch.device("cpu")
        if gpu_id >= 0:
            print("[!] Yêu cầu GPU (--gpu >= 0) nhưng torch.cuda.is_available() == False → dùng CPU (chậm).")
            cv = getattr(torch.version, "cuda", None)
            if cv is None:
                print("    Nguyên nhân thường gặp: bản PyTorch CPU-only (torch.version.cuda is None).")
            cuda311 = _GOC_DU_AN / "ai_env_cuda311" / "Scripts" / "python.exe"
            if cuda311.is_file():
                print(f"    Gợi ý: chạy script bằng: {cuda311}")
        else:
            print("[!] Sử dụng CPU (--gpu -1); huấn luyện sẽ chậm hơn GPU.")
    return thiet_bi


def _tham_so_dataloader(tham_so, thiet_bi, *, shuffle: bool, sampler):
    """pin_memory + persistent_workers/prefetch khi có worker; an toàn với phiên bản torch cũ."""
    pin_mem = thiet_bi.type == "cuda"
    kw = dict(
        batch_size=tham_so.kich_thuoc_batch,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=tham_so.so_worker,
        pin_memory=pin_mem,
    )
    if tham_so.so_worker > 0:
        sig = inspect.signature(DataLoader.__init__)
        if "persistent_workers" in sig.parameters:
            kw["persistent_workers"] = True
        if "prefetch_factor" in sig.parameters:
            kw["prefetch_factor"] = 2
    return kw


def tai_du_lieu(tham_so, thiet_bi):
    """
    Tải và chuẩn bị dữ liệu từ VAIPE với bounding box
    
    Sơ đồ pipeline dữ liệu:
    ┌─────────────────────────────────────────────────────────────┐
    │  Ảnh gốc VAIPE  ──► Crop theo BBox ──► Resize 224x224      │
    │         │                                    │              │
    │         └──► Histogram màu ──────────────────┤              │
    │                                              ▼              │
    │                                    Augmentation (train)     │
    │                                              │              │
    │                                    Normalize [0,1]          │
    └─────────────────────────────────────────────────────────────┘
    """
    print("\n[1/4] Đang tải dữ liệu...")

    pill_root = getattr(tham_so, "thu_muc_anh_pill_base_x", None) or None
    if pill_root:
        if not os.path.isdir(pill_root):
            raise FileNotFoundError(f"--thu-muc-anh-pill-base-x không hợp lệ: {pill_root}")
        print(f"    [Pill_Base_X] Dùng ảnh toàn khung từ: {pill_root}")
        print("    [Pill_Base_X] Đã tắt crop bbox để khớp ảnh upload trên web.")
    su_dung_bbox = False if pill_root else tham_so.su_dung_bbox

    # Tham số augmentation cho tập train
    tham_so_augment = {
        'random_flip': True,
        'random_rotate': 15,
        'color_jitter': 0.2,
        'random_crop': True,
    }

    def _gh_mau(x):
        return int(x) if x and int(x) > 0 else None

    gh_train = _gh_mau(getattr(tham_so, "giai_han_mau_train", 0))
    gh_val = _gh_mau(getattr(tham_so, "giai_han_mau_val", 0))
    gh_test = _gh_mau(getattr(tham_so, "giai_han_mau_test", 0))

    # Tải tập train
    tap_train = BoDuLieuVAIPE(
        duong_dan=tham_so.duong_dan_du_lieu,
        file_nhan=tham_so.duong_dan_nhan,
        che_do='train',
        su_dung_bbox=su_dung_bbox,
        luong_bsung=tham_so.luong_bsung,
        kich_thuoc_anh=224,
        tham_so_augment=tham_so_augment,
        thu_muc_anh_pill_base_x=pill_root,
        giai_han_mau=gh_train,
    )

    # Tải tập validation
    tap_val = BoDuLieuVAIPE(
        duong_dan=tham_so.duong_dan_du_lieu,
        file_nhan=tham_so.duong_dan_nhan,
        che_do='val',
        su_dung_bbox=su_dung_bbox,
        luong_bsung=tham_so.luong_bsung,
        kich_thuoc_anh=224,
        tham_so_augment=None,  # Không augment khi validate
        thu_muc_anh_pill_base_x=pill_root,
        giai_han_mau=gh_val,
    )

    # Tải tập test
    tap_test = BoDuLieuVAIPE(
        duong_dan=tham_so.duong_dan_du_lieu,
        file_nhan=tham_so.duong_dan_nhan,
        che_do='test',
        su_dung_bbox=su_dung_bbox,
        luong_bsung=tham_so.luong_bsung,
        kich_thuoc_anh=224,
        tham_so_augment=None,
        thu_muc_anh_pill_base_x=pill_root,
        giai_han_mau=gh_test,
    )

    # Tạo DataLoader
    su_dung_sampler = tham_so.xu_ly_mat_can_bang in {'oversampling', 'smote'}
    sampler_train = None
    if su_dung_sampler:
        trong_so_mau = tap_train.lay_trong_so_can_bang()
        sampler_train = WeightedRandomSampler(
            trong_so_mau,
            num_samples=len(trong_so_mau),
            replacement=True
        )
        if tham_so.xu_ly_mat_can_bang == 'smote':
            print("    [!] Chế độ 'smote' đang dùng class-balanced sampler cho dữ liệu ảnh.")
            print("        (SMOTE ảnh đầy đủ không ổn định, nên dùng oversampling an toàn)")

    tai_train = DataLoader(
        tap_train,
        **_tham_so_dataloader(
            tham_so, thiet_bi,
            shuffle=False if sampler_train is not None else True,
            sampler=sampler_train,
        ),
    )

    tai_val = DataLoader(
        tap_val,
        **_tham_so_dataloader(tham_so, thiet_bi, shuffle=False, sampler=None),
    )

    tai_test = DataLoader(
        tap_test,
        **_tham_so_dataloader(tham_so, thiet_bi, shuffle=False, sampler=None),
    )

    # In thống kê dữ liệu
    print(f"    Tập train : {len(tap_train):,} mẫu")
    print(f"    Tập val   : {len(tap_val):,} mẫu")
    print(f"    Tập test  : {len(tap_test):,} mẫu")

    # In phân phối nhãn
    print("\n    Phân phối mức độ tác dụng phụ (train):")
    phan_phoi = tap_train.lay_phan_phoi_nhan()
    ten_muc_do = ['Nhẹ (Mức 1)', 'Trung bình (Mức 2)',
                  'Nặng (Mức 3)', 'Tử vong (Mức 4)']
    for i, (ten, so_luong) in enumerate(zip(ten_muc_do, phan_phoi)):
        ti_le = so_luong / sum(phan_phoi) * 100
        print(f"      {ten}: {so_luong:,} ({ti_le:.1f}%)")

    if any(v == 0 for v in phan_phoi):
        print("    [!] Cảnh báo: thiếu ít nhất 1 lớp trong tập train.")
        print("        Hãy dùng CSV đã chuẩn hóa từ pipeline FAERS để đảm bảo đủ 4 lớp.")

    return tai_train, tai_val, tai_test, tap_train


def xay_dung_mo_hinh(tham_so, thiet_bi, trong_so_lop=None):
    """
    Xây dựng mô hình Deep Neural Network
    
    Kiến trúc tổng quát (kế thừa từ CG-IMIF):
    ┌──────────────────────────────────────────────────────────────┐
    │  RGB Image ──► Backbone (ResNet50) ──► Feature RGB          │
    │                                              │               │
    │  Color Hist ──► FC Layers ──► Feature HST ──┤               │
    │                                              ▼               │
    │                              Projection Layers (IMIF)        │
    │                                              │               │
    │                              Fusion Features                 │
    │                                              │               │
    │                              Classifier Head (4 classes)     │
    └──────────────────────────────────────────────────────────────┘
    """
    print("\n[2/4] Đang xây dựng mô hình...")

    mo_hinh = MangPhanLoaiTacDungPhu(
        kien_truc=tham_so.kien_truc,
        so_lop=tham_so.so_lop_phan_loai,
        luong_bsung=tham_so.luong_bsung,
        co_che_hop_nhat=tham_so.co_che_hop_nhat,
        ti_le_dropout=tham_so.ti_le_dropout,
        co_tinh_nang_truoc=True  # Dùng pretrained ImageNet
    )

    mo_hinh = mo_hinh.to(thiet_bi)

    # Đếm tham số
    tong_tham_so = sum(p.numel() for p in mo_hinh.parameters())
    tham_so_huan_luyen = sum(p.numel() for p in mo_hinh.parameters() if p.requires_grad)
    print(f"    Tổng tham số        : {tong_tham_so:,}")
    print(f"    Tham số huấn luyện  : {tham_so_huan_luyen:,}")

    return mo_hinh


def thiet_lap_ham_mat_mat(phuong_phap, trong_so_lop, focal_alpha, focal_gamma, thiet_bi):
    """
    Thiết lập hàm mất mát với xử lý mất cân bằng lớp
    
    Các phương pháp:
    - focal_loss  : Focal Loss - tập trung vào mẫu khó
    - class_weight: Weighted Cross-Entropy - gán trọng số cho lớp thiểu số
    - oversampling: Oversample lớp thiểu số trong DataLoader
    - smote       : SMOTE trong không gian đặc trưng
    """
    from ham_mat_mat import FocalLoss

    if phuong_phap == 'focal_loss':
        ham_mat_mat = FocalLoss(
            alpha=focal_alpha,
            gamma=focal_gamma,
            trong_so_lop=trong_so_lop
        ).to(thiet_bi)
        print(f"    Hàm mất mát: Focal Loss (α={focal_alpha}, γ={focal_gamma})")

    elif phuong_phap == 'class_weight':
        # Tính trọng số nghịch đảo tần suất
        trong_so = torch.tensor(trong_so_lop, dtype=torch.float32).to(thiet_bi)
        trong_so = 1.0 / trong_so
        trong_so = trong_so / trong_so.sum()
        ham_mat_mat = nn.CrossEntropyLoss(weight=trong_so)
        print(f"    Hàm mất mát: Weighted Cross-Entropy")
        print(f"    Trọng số lớp: {trong_so.cpu().numpy().round(3)}")

    else:
        ham_mat_mat = nn.CrossEntropyLoss()
        print(f"    Hàm mất mát: Cross-Entropy chuẩn")

    return ham_mat_mat


def chay_thi_nghiem(tham_so):
    """Hàm chính điều phối toàn bộ quá trình thí nghiệm"""

    tham_so.duong_dan_du_lieu = chuan_hoa_duong_dan(tham_so.duong_dan_du_lieu)
    tham_so.duong_dan_nhan = chuan_hoa_duong_dan(tham_so.duong_dan_nhan)
    if getattr(tham_so, "thu_muc_anh_pill_base_x", None):
        tham_so.thu_muc_anh_pill_base_x = chuan_hoa_duong_dan(tham_so.thu_muc_anh_pill_base_x)

    # 0. In cấu hình
    kiem_tra_cau_hinh(tham_so)

    # 0.1. Thiết lập seed và thiết bị
    thiet_lap_seed(tham_so.seed)
    thiet_bi = thiet_lap_thiet_bi(tham_so.gpu)

    # 0.2. Tạo thư mục kết quả
    thu_muc_ket_qua = tao_thu_muc_ket_qua(tham_so.duong_dan_ket_qua, tham_so.ten_thi_nghiem)
    writer = SummaryWriter(log_dir=os.path.join(thu_muc_ket_qua, 'tensorboard'))

    # Lưu cấu hình
    with open(os.path.join(thu_muc_ket_qua, 'cau_hinh.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(tham_so), f, ensure_ascii=False, indent=2)

    # 1. Tải dữ liệu
    tai_train, tai_val, tai_test, tap_train = tai_du_lieu(tham_so, thiet_bi)

    # 2. Xây dựng mô hình
    trong_so_lop = tap_train.lay_phan_phoi_nhan()
    mo_hinh = xay_dung_mo_hinh(tham_so, thiet_bi, trong_so_lop)

    if tham_so.chi_danh_gia:
        # Chỉ đánh giá mô hình đã lưu
        assert tham_so.mo_hinh_da_luu is not None, "Cần cung cấp đường dẫn mô hình!"
        trang_thai = torch.load(tham_so.mo_hinh_da_luu, map_location=thiet_bi)
        mo_hinh.load_state_dict(trang_thai['mo_hinh'])
        print(f"[✓] Đã tải mô hình từ: {tham_so.mo_hinh_da_luu}")
    else:
        # 3. Thiết lập hàm mất mát và optimizer
        print("\n[3/4] Đang thiết lập quá trình huấn luyện...")
        ham_mat_mat = thiet_lap_ham_mat_mat(
            tham_so.xu_ly_mat_can_bang,
            trong_so_lop,
            tham_so.focal_alpha,
            tham_so.focal_gamma,
            thiet_bi
        )

        optimizer = optim.AdamW(
            mo_hinh.parameters(),
            lr=tham_so.ty_le_hoc,
            weight_decay=tham_so.trong_so_suy_giam
        )

        # Learning rate scheduler - giảm dần theo Cosine Annealing
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=tham_so.so_epoch,
            eta_min=tham_so.ty_le_hoc * 0.01
        )

        # 4. Huấn luyện mô hình
        print(f"\n[4/4] Bắt đầu huấn luyện ({tham_so.so_epoch} epochs)...")
        trainer = HuanLuyenVaPhanLoai(
            mo_hinh=mo_hinh,
            tai_train=tai_train,
            tai_val=tai_val,
            ham_mat_mat=ham_mat_mat,
            optimizer=optimizer,
            scheduler=scheduler,
            thiet_bi=thiet_bi,
            thu_muc_luu=thu_muc_ket_qua,
            writer=writer,
            so_lop=tham_so.so_lop_phan_loai,
            kien_nhan_dung_som=tham_so.kien_nhan_dung_som
        )

        ket_qua_huan_luyen = trainer.huan_luyen(so_epoch=tham_so.so_epoch)

        # Lưu kết quả huấn luyện
        luu_ket_qua(ket_qua_huan_luyen, os.path.join(thu_muc_ket_qua, 'ket_qua_huan_luyen.json'))

    # 5. Đánh giá trên tập test
    print("\n" + "=" * 70)
    print("  ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST")
    print("=" * 70)

    ket_qua_test = HuanLuyenVaPhanLoai.danh_gia(
        mo_hinh=mo_hinh,
        tai_du_lieu=tai_test,
        thiet_bi=thiet_bi,
        so_lop=tham_so.so_lop_phan_loai,
        thu_muc_ket_qua=thu_muc_ket_qua
    )

    # In kết quả
    ten_muc_do = ['Nhẹ', 'Trung bình', 'Nặng', 'Tử vong']
    print(f"\n  Độ chính xác tổng thể  : {ket_qua_test['accuracy']:.4f} ({ket_qua_test['accuracy']*100:.2f}%)")
    print(f"  Macro F1-Score          : {ket_qua_test['macro_f1']:.4f}")
    print(f"  Weighted F1-Score       : {ket_qua_test['weighted_f1']:.4f}")
    auc_disp = ket_qua_test['auc_roc']
    print(f"  AUC-ROC (macro)         : {auc_disp:.4f}" if auc_disp is not None else "  AUC-ROC (macro)         : N/A (không tính được)")
    print(f"\n  Kết quả chi tiết theo mức độ:")
    for i, ten in enumerate(ten_muc_do):
        print(f"    Mức {i+1} - {ten:12s}: "
              f"P={ket_qua_test['precision'][i]:.3f}  "
              f"R={ket_qua_test['recall'][i]:.3f}  "
              f"F1={ket_qua_test['f1'][i]:.3f}")

    # Vẽ biểu đồ kết quả
    ve_bieu_do_ket_qua(ket_qua_test, thu_muc_ket_qua, ten_muc_do)

    # Lưu kết quả test
    luu_ket_qua(ket_qua_test, os.path.join(thu_muc_ket_qua, 'ket_qua_test.json'))

    print(f"\n[✓] Kết quả đã lưu tại: {thu_muc_ket_qua}")
    writer.close()

    return ket_qua_test


if __name__ == '__main__':
    tham_so = phan_tich_tham_so()
    chay_thi_nghiem(tham_so)
