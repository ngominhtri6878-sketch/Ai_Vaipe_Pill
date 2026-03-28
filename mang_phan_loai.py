

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class KhoiProjection(nn.Module):
    """
    Khối Projection Layer trong IMIF.
    Chiếu đặc trưng từ các luồng vào không gian embedding chung.
    
    FC → BN → ReLU → Dropout → FC → BN
    """
    def __init__(self, chieu_vao, chieu_ra, ti_le_dropout=0.3):
        super(KhoiProjection, self).__init__()
        chieu_an = (chieu_vao + chieu_ra) // 2

        self.mang = nn.Sequential(
            nn.Linear(chieu_vao, chieu_an),
            nn.BatchNorm1d(chieu_an),
            nn.ReLU(inplace=True),
            nn.Dropout(p=ti_le_dropout),
            nn.Linear(chieu_an, chieu_ra),
            nn.BatchNorm1d(chieu_ra)
        )

    def forward(self, x):
        return self.mang(x)


class MangXuLyDacTrungBo(nn.Module):
    """
    Mạng xử lý đặc trưng bổ sung (luồng Y).
    Dùng cho histogram màu (128-D) hoặc đặc trưng biên (128-D).
    
    Kiến trúc: 128 → 256 → 512
    """
    def __init__(self, chieu_vao=128, chieu_ra=512, ti_le_dropout=0.3):
        super(MangXuLyDacTrungBo, self).__init__()

        self.mang = nn.Sequential(
            nn.Linear(chieu_vao, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=ti_le_dropout),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.mang(x)


class MangPhanLoaiTacDungPhu(nn.Module):
    """
    Mô hình chính cho phân loại mức độ nặng tác dụng phụ.
    
    Tham số:
        kien_truc        : Tên backbone ('resnet50', 'resnet101', 'efficientnet_b0', 'vgg16')
        so_lop           : Số lớp phân loại (4 cho 4 mức độ tác dụng phụ)
        luong_bsung      : Loại luồng bổ sung ('mau_sac', 'bien', 'ket_hop', 'khong')
        co_che_hop_nhat  : Cơ chế fusion ('som'=early, 'trung_gian'=intermediate, 'muon'=late)
        ti_le_dropout    : Tỉ lệ dropout
        co_tinh_nang_truoc: Dùng trọng số pretrained ImageNet
    
    Sơ đồ kiến trúc (Intermediate Fusion):
    ┌────────────────────────────────────────────────────────────────┐
    │                                                                │
    │   RGB Ảnh ──► Backbone ──► GAP ──► [2048-D]                  │
    │                                         │                     │
    │                            Projection_RGB ──► [512-D] ──►    │
    │                                                         ├─► Concat[1024-D]
    │   Đặc trưng ──► FC Layers ──► [512-D]                  │     │
    │     bổ sung                       │                     │     ▼
    │                            Projection_BSung ──► [512-D]─┘   FC
    │                                                              │
    │                                                         Softmax (4)
    └────────────────────────────────────────────────────────────────┘
    """

    # Kích thước đặc trưng bổ sung theo loại
    KICH_THUOC_DAC_TRUNG = {
        'mau_sac': 128,    # Histogram HSV: 64+32+32
        'bien'   : 128,    # Edge features: 8x8 grid
        'ket_hop': 256,    # Màu + Biên
        'khong'  : 0
    }

    def __init__(self, kien_truc='resnet50', so_lop=4,
                 luong_bsung='mau_sac', co_che_hop_nhat='trung_gian',
                 ti_le_dropout=0.5, co_tinh_nang_truoc=True):

        super(MangPhanLoaiTacDungPhu, self).__init__()

        self.kien_truc = kien_truc
        self.so_lop = so_lop
        self.luong_bsung = luong_bsung
        self.co_che_hop_nhat = co_che_hop_nhat
        self.ti_le_dropout = ti_le_dropout

        # ── 1. Backbone (Luồng RGB chính) ──
        self.backbone, chieu_backbone = self._tao_backbone(kien_truc, co_tinh_nang_truoc)

        # ── 2. Mạng xử lý luồng bổ sung ──
        chieu_dac_trung_bo = self.KICH_THUOC_DAC_TRUNG.get(luong_bsung, 0)
        self.co_luong_bsung = (chieu_dac_trung_bo > 0)

        if self.co_luong_bsung:
            self.mang_bo = MangXuLyDacTrungBo(
                chieu_vao=chieu_dac_trung_bo,
                chieu_ra=512,
                ti_le_dropout=ti_le_dropout * 0.6
            )

        # ── 3. Projection Layers (trong IMIF) ──
        chieu_projection = 512

        if co_che_hop_nhat == 'trung_gian' and self.co_luong_bsung:
            # Intermediate Fusion: mỗi luồng có projection riêng
            self.projection_rgb = KhoiProjection(
                chieu_vao=chieu_backbone,
                chieu_ra=chieu_projection,
                ti_le_dropout=ti_le_dropout * 0.6
            )
            self.projection_bsung = KhoiProjection(
                chieu_vao=512,
                chieu_ra=chieu_projection,
                ti_le_dropout=ti_le_dropout * 0.6
            )
            chieu_fusion = chieu_projection * 2  # 1024

        elif co_che_hop_nhat == 'som' and self.co_luong_bsung:
            # Early Fusion: ghép trước rồi projection chung
            self.projection_chung = KhoiProjection(
                chieu_vao=chieu_backbone + 512,
                chieu_ra=chieu_projection * 2,
                ti_le_dropout=ti_le_dropout * 0.6
            )
            chieu_fusion = chieu_projection * 2

        elif co_che_hop_nhat == 'muon' and self.co_luong_bsung:
            # Late Fusion: mỗi luồng có classifier riêng, ghép ở cuối
            self.dau_rgb = nn.Linear(chieu_backbone, so_lop)
            self.dau_bsung = nn.Linear(512, so_lop)
            # Fusion bằng learned weights
            self.trong_so_hop_nhat = nn.Parameter(torch.ones(2) / 2)
            chieu_fusion = 0  # Không dùng FC cuối

        else:
            # Chỉ dùng luồng RGB
            chieu_fusion = chieu_backbone

        # ── 4. Classifier Head ──
        if co_che_hop_nhat != 'muon':
            self.dau_phan_loai = nn.Sequential(
                nn.Dropout(p=ti_le_dropout),
                nn.Linear(chieu_fusion, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=ti_le_dropout * 0.5),
                nn.Linear(256, so_lop)
            )

    def _tao_backbone(self, ten, co_tinh_nang_truoc):
        """Tạo backbone pretrained và bỏ lớp FC gốc"""
        # Dùng Weights API mới (torchvision >= 0.13) thay cho pretrained=bool
        if ten == 'resnet50':
            w = models.ResNet50_Weights.IMAGENET1K_V1 if co_tinh_nang_truoc else None
            mo_hinh = models.resnet50(weights=w)
            chieu_ra = mo_hinh.fc.in_features
            mo_hinh.fc = nn.Identity()

        elif ten == 'resnet101':
            w = models.ResNet101_Weights.IMAGENET1K_V1 if co_tinh_nang_truoc else None
            mo_hinh = models.resnet101(weights=w)
            chieu_ra = mo_hinh.fc.in_features
            mo_hinh.fc = nn.Identity()

        elif ten == 'efficientnet_b0':
            w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if co_tinh_nang_truoc else None
            mo_hinh = models.efficientnet_b0(weights=w)
            chieu_ra = mo_hinh.classifier[1].in_features
            mo_hinh.classifier = nn.Identity()

        elif ten == 'vgg16':
            w = models.VGG16_Weights.IMAGENET1K_V1 if co_tinh_nang_truoc else None
            mo_hinh = models.vgg16(weights=w)
            chieu_ra = 4096
            mo_hinh.classifier = mo_hinh.classifier[:-1]

        else:
            raise ValueError(f"Kiến trúc không hỗ trợ: {ten}")

        return mo_hinh, chieu_ra

    def forward(self, anh, dac_trung_bo=None):
        """
        Forward pass qua mô hình.
        
        Args:
            anh         : Tensor ảnh [B, 3, H, W]
            dac_trung_bo: Tensor đặc trưng bổ sung [B, D] (None nếu không dùng)
        
        Returns:
            logits: Tensor [B, so_lop] - điểm thô trước Softmax
        """
        # Luồng RGB qua backbone
        dac_trung_rgb = self.backbone(anh)

        # Không có luồng bổ sung
        if not self.co_luong_bsung or dac_trung_bo is None:
            return self.dau_phan_loai(dac_trung_rgb)

        # Luồng bổ sung qua FC layers
        dac_trung_y = self.mang_bo(dac_trung_bo)

        # Hợp nhất theo cơ chế đã chọn
        if self.co_che_hop_nhat == 'trung_gian':
            # Intermediate Fusion (IMIF): projection riêng → concat
            proj_rgb  = self.projection_rgb(dac_trung_rgb)
            proj_bsung = self.projection_bsung(dac_trung_y)
            dac_trung_hop_nhat = torch.cat([proj_rgb, proj_bsung], dim=1)
            return self.dau_phan_loai(dac_trung_hop_nhat)

        elif self.co_che_hop_nhat == 'som':
            # Early Fusion: concat → projection chung
            dac_trung_ghep = torch.cat([dac_trung_rgb, dac_trung_y], dim=1)
            dac_trung_hop_nhat = self.projection_chung(dac_trung_ghep)
            return self.dau_phan_loai(dac_trung_hop_nhat)

        elif self.co_che_hop_nhat == 'muon':
            # Late Fusion: logits riêng → weighted sum
            logit_rgb  = self.dau_rgb(dac_trung_rgb)
            logit_bsung = self.dau_bsung(dac_trung_y)
            trong_so = F.softmax(self.trong_so_hop_nhat, dim=0)
            return trong_so[0] * logit_rgb + trong_so[1] * logit_bsung

    def lay_dac_trung(self, anh, dac_trung_bo=None):
        """Lấy vector đặc trưng trước khi phân loại (dùng cho trực quan hóa)"""
        dac_trung_rgb = self.backbone(anh)

        if not self.co_luong_bsung or dac_trung_bo is None:
            return dac_trung_rgb

        dac_trung_y = self.mang_bo(dac_trung_bo)

        if self.co_che_hop_nhat == 'trung_gian':
            proj_rgb   = self.projection_rgb(dac_trung_rgb)
            proj_bsung = self.projection_bsung(dac_trung_y)
            return torch.cat([proj_rgb, proj_bsung], dim=1)
        else:
            return torch.cat([dac_trung_rgb, dac_trung_y], dim=1)
