

import os
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Không hiển thị cửa sổ, chỉ lưu file
import seaborn as sns


class HuanLuyenVaPhanLoai:
    """
    Lớp quản lý toàn bộ quá trình huấn luyện và đánh giá.
    
    Tính năng:
    - Vòng lặp train/val với early stopping
    - Lưu checkpoint tốt nhất theo val F1-macro
    - Ghi TensorBoard logs
    - Đánh giá đa metric cho dữ liệu mất cân bằng
    """

    def __init__(self, mo_hinh, tai_train, tai_val, ham_mat_mat,
                 optimizer, scheduler, thiet_bi, thu_muc_luu,
                 writer=None, so_lop=4, kien_nhan_dung_som=10):

        self.mo_hinh = mo_hinh
        self.tai_train = tai_train
        self.tai_val = tai_val
        self.ham_mat_mat = ham_mat_mat
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.thiet_bi = thiet_bi
        self.thu_muc_luu = thu_muc_luu
        self.writer = writer
        self.so_lop = so_lop
        self.kien_nhan_dung_som = kien_nhan_dung_som

        # Theo dõi kết quả tốt nhất
        self.f1_val_tot_nhat = 0.0
        self.epoch_tot_nhat = 0

        # Lịch sử huấn luyện
        self.lich_su = {
            'mat_mat_train': [], 'mat_mat_val': [],
            'do_chinh_xac_train': [], 'do_chinh_xac_val': [],
            'f1_macro_val': [], 'ty_le_hoc': []
        }

    def _buoc_train(self, epoch):
        """Một epoch huấn luyện trên tập train"""
        self.mo_hinh.train()
        tong_mat_mat = 0.0  # Tổng loss (có trọng số theo batch size)
        du_doan_dung = 0
        tong_mau = 0

        for chi_so_batch, batch in enumerate(self.tai_train):
            anh    = batch['anh'].to(self.thiet_bi)
            nhan   = batch['nhan'].to(self.thiet_bi)
            dac_trung_bo = batch.get('dac_trung_bo')
            if dac_trung_bo is not None:
                dac_trung_bo = dac_trung_bo.to(self.thiet_bi)

            # Forward
            self.optimizer.zero_grad()
            logits = self.mo_hinh(anh, dac_trung_bo)
            mat_mat = self.ham_mat_mat(logits, nhan)

            # Backward
            mat_mat.backward()
            torch.nn.utils.clip_grad_norm_(self.mo_hinh.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Thống kê: loss trung bình theo mẫu (weighted by batch size)
            kich_thuoc_batch = nhan.size(0)
            tong_mat_mat += mat_mat.item() * kich_thuoc_batch
            _, du_doan = torch.max(logits, 1)
            du_doan_dung += (du_doan == nhan).sum().item()
            tong_mau += kich_thuoc_batch

            if (chi_so_batch + 1) % 20 == 0:
                print(f"    Batch [{chi_so_batch+1}/{len(self.tai_train)}] "
                      f"Mất mát: {mat_mat.item():.4f}")

        mat_mat_tb = tong_mat_mat / tong_mau if tong_mau > 0 else 0.0
        do_chinh_xac = du_doan_dung / tong_mau if tong_mau > 0 else 0.0
        return mat_mat_tb, do_chinh_xac

    @torch.no_grad()
    def _buoc_val(self):
        """Một epoch validation trên tập val (không train, không dropout)"""
        self.mo_hinh.eval()
        tong_mat_mat = 0.0
        tong_mau_val = 0
        tat_ca_nhan = []
        tat_ca_du_doan = []
        tat_ca_xac_suat = []

        for batch in self.tai_val:
            anh    = batch['anh'].to(self.thiet_bi)
            nhan   = batch['nhan'].to(self.thiet_bi)
            dac_trung_bo = batch.get('dac_trung_bo')
            if dac_trung_bo is not None:
                dac_trung_bo = dac_trung_bo.to(self.thiet_bi)

            logits = self.mo_hinh(anh, dac_trung_bo)
            mat_mat = self.ham_mat_mat(logits, nhan)

            xac_suat = F.softmax(logits, dim=1)
            _, du_doan = torch.max(logits, 1)

            kich_thuoc_batch = nhan.size(0)
            tong_mat_mat += mat_mat.item() * kich_thuoc_batch
            tong_mau_val += kich_thuoc_batch
            tat_ca_nhan.extend(nhan.cpu().numpy())
            tat_ca_du_doan.extend(du_doan.cpu().numpy())
            tat_ca_xac_suat.extend(xac_suat.cpu().numpy())

        # Loss trung bình theo mẫu (cùng cách tính với train để so sánh)
        mat_mat_tb = tong_mat_mat / tong_mau_val if tong_mau_val > 0 else 0.0
        do_chinh_xac = np.mean(np.array(tat_ca_nhan) == np.array(tat_ca_du_doan))
        f1_macro = f1_score(tat_ca_nhan, tat_ca_du_doan, average='macro', zero_division=0)

        return mat_mat_tb, do_chinh_xac, f1_macro

    def huan_luyen(self, so_epoch):
        """Vòng lặp huấn luyện chính với early stopping"""
        print(f"\n  {'─'*60}")
        dem_kien_nhan = 0

        for epoch in range(1, so_epoch + 1):
            print(f"\n  Epoch [{epoch}/{so_epoch}]")

            # Train
            mat_mat_train, dca_train = self._buoc_train(epoch)

            # Validation
            mat_mat_val, dca_val, f1_macro = self._buoc_val()

            # Cập nhật learning rate
            ty_le_hoc_hien_tai = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()

            # Ghi lịch sử
            self.lich_su['mat_mat_train'].append(mat_mat_train)
            self.lich_su['mat_mat_val'].append(mat_mat_val)
            self.lich_su['do_chinh_xac_train'].append(dca_train)
            self.lich_su['do_chinh_xac_val'].append(dca_val)
            self.lich_su['f1_macro_val'].append(f1_macro)
            self.lich_su['ty_le_hoc'].append(ty_le_hoc_hien_tai)

            # Ghi TensorBoard
            if self.writer:
                self.writer.add_scalar('MatMat/Train', mat_mat_train, epoch)
                self.writer.add_scalar('MatMat/Val', mat_mat_val, epoch)
                self.writer.add_scalar('DoChinhXac/Train', dca_train, epoch)
                self.writer.add_scalar('DoChinhXac/Val', dca_val, epoch)
                self.writer.add_scalar('F1Macro/Val', f1_macro, epoch)
                self.writer.add_scalar('TyLeHoc', ty_le_hoc_hien_tai, epoch)

            # In kết quả epoch
            dau_sao = '★' if f1_macro > self.f1_val_tot_nhat else ' '
            print(f"  {dau_sao} Train: Mất mát={mat_mat_train:.4f}, ĐCX={dca_train:.4f}")
            print(f"    Val  : Mất mát={mat_mat_val:.4f}, ĐCX={dca_val:.4f}, F1={f1_macro:.4f}")
            print(f"    LR   : {ty_le_hoc_hien_tai:.2e}")

            # Lưu checkpoint tốt nhất
            if f1_macro > self.f1_val_tot_nhat:
                self.f1_val_tot_nhat = f1_macro
                self.epoch_tot_nhat = epoch
                dem_kien_nhan = 0
                self._luu_checkpoint(epoch, f1_macro)
                print(f"  [✓] Đã lưu checkpoint tốt nhất (F1={f1_macro:.4f})")
            else:
                dem_kien_nhan += 1

            # Early stopping
            if dem_kien_nhan >= self.kien_nhan_dung_som:
                print(f"\n  [!] Early stopping sau {self.kien_nhan_dung_som} epochs không cải thiện.")
                print(f"      Epoch tốt nhất: {self.epoch_tot_nhat} (F1={self.f1_val_tot_nhat:.4f})")
                break

        print(f"\n  {'─'*60}")
        print(f"  Huấn luyện hoàn tất!")
        print(f"  Epoch tốt nhất: {self.epoch_tot_nhat} | Val F1 tốt nhất: {self.f1_val_tot_nhat:.4f}")

        # Vẽ biểu đồ lịch sử huấn luyện
        self._ve_lich_su_huan_luyen()

        return self.lich_su

    def _luu_checkpoint(self, epoch, f1):
        """Lưu checkpoint mô hình"""
        duong_dan = os.path.join(self.thu_muc_luu, 'mo_hinh_tot_nhat.pth')
        torch.save({
            'epoch': epoch,
            'mo_hinh': self.mo_hinh.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'f1_macro_val': f1,
        }, duong_dan)

    def _ve_lich_su_huan_luyen(self):
        """Vẽ biểu đồ lịch sử loss và accuracy (Train vs Val trên tập holdout)"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Lịch sử Huấn luyện - Phân loại Mức độ Tác dụng phụ', fontsize=14)

        epochs = range(1, len(self.lich_su['mat_mat_train']) + 1)

        # Biểu đồ mất mát: Train = tập train, Val = tập validation (holdout)
        axes[0].plot(epochs, self.lich_su['mat_mat_train'], 'b-o', label='Train Loss', markersize=3)
        axes[0].plot(epochs, self.lich_su['mat_mat_val'],   'r-o', label='Val Loss',   markersize=3)
        axes[0].set_title('Mất mát (Loss) — Train vs Val')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Biểu đồ accuracy & F1
        axes[1].plot(epochs, self.lich_su['do_chinh_xac_train'], 'b-o', label='Train ĐCX', markersize=3)
        axes[1].plot(epochs, self.lich_su['do_chinh_xac_val'],   'r-o', label='Val ĐCX',   markersize=3)
        axes[1].plot(epochs, self.lich_su['f1_macro_val'],        'g-s', label='Val F1-Macro', markersize=3)
        axes[1].set_title('Độ chính xác (Train vs Val) và F1-Macro (Val)')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Score')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        duong_dan = os.path.join(self.thu_muc_luu, 'lich_su_huan_luyen.png')
        plt.savefig(duong_dan, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [✓] Đã lưu biểu đồ: {duong_dan}")

    @staticmethod
    @torch.no_grad()
    def danh_gia(mo_hinh, tai_du_lieu, thiet_bi, so_lop, thu_muc_ket_qua):
        """
        Đánh giá toàn diện trên tập test.
        
        Trả về dict chứa: accuracy, precision, recall, f1, auc_roc,
                          ma_tran_nham_lan, bao_cao_phan_loai
        """
        mo_hinh.eval()

        tat_ca_nhan = []
        tat_ca_du_doan = []
        tat_ca_xac_suat = []

        for batch in tai_du_lieu:
            anh    = batch['anh'].to(thiet_bi)
            nhan   = batch['nhan'].to(thiet_bi)
            dac_trung_bo = batch.get('dac_trung_bo')
            if dac_trung_bo is not None:
                dac_trung_bo = dac_trung_bo.to(thiet_bi)

            logits    = mo_hinh(anh, dac_trung_bo)
            xac_suat  = F.softmax(logits, dim=1)
            _, du_doan = torch.max(logits, 1)

            tat_ca_nhan.extend(nhan.cpu().numpy())
            tat_ca_du_doan.extend(du_doan.cpu().numpy())
            tat_ca_xac_suat.extend(xac_suat.cpu().numpy())

        nhan_np     = np.array(tat_ca_nhan)
        du_doan_np  = np.array(tat_ca_du_doan)
        xac_suat_np = np.array(tat_ca_xac_suat)

        # Tính các metric — labels=list(range(so_lop)) đảm bảo đủ so_lop giá trị
        # kể cả khi tập test thiếu một số lớp
        nhan_lop = list(range(so_lop))
        do_chinh_xac = np.mean(nhan_np == du_doan_np)
        precision = precision_score(nhan_np, du_doan_np, average=None,
                                    labels=nhan_lop, zero_division=0)
        recall    = recall_score(nhan_np, du_doan_np, average=None,
                                 labels=nhan_lop, zero_division=0)
        f1        = f1_score(nhan_np, du_doan_np, average=None,
                             labels=nhan_lop, zero_division=0)
        macro_f1  = f1_score(nhan_np, du_doan_np, average='macro',
                             labels=nhan_lop, zero_division=0)
        weighted_f1 = f1_score(nhan_np, du_doan_np, average='weighted',
                               labels=nhan_lop, zero_division=0)

        # AUC-ROC (one-vs-rest cho multi-class)
        try:
            lop_co_mat = np.unique(nhan_np)
            auc_roc = roc_auc_score(
                nhan_np,
                xac_suat_np[:, lop_co_mat],
                multi_class='ovr',
                average='macro',
                labels=lop_co_mat,
            )
        except Exception:
            auc_roc = 0.0
        # JSON không hỗ trợ NaN — chuyển thành null
        auc_roc_val = float(auc_roc)
        if np.isnan(auc_roc_val) or np.isinf(auc_roc_val):
            auc_roc_val = None

        # Ma trận nhầm lẫn
        ma_tran = confusion_matrix(nhan_np, du_doan_np)

        # Vẽ ma trận nhầm lẫn
        ten_muc_do = ['Nhẹ\n(M1)', 'Trung bình\n(M2)', 'Nặng\n(M3)', 'Tử vong\n(M4)']
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            ma_tran, annot=True, fmt='d', cmap='Blues',
            xticklabels=ten_muc_do[:so_lop],
            yticklabels=ten_muc_do[:so_lop],
            ax=ax
        )
        ax.set_title('Ma trận Nhầm lẫn - Phân loại Mức độ Tác dụng phụ', pad=15)
        ax.set_xlabel('Dự đoán')
        ax.set_ylabel('Thực tế')
        plt.tight_layout()
        plt.savefig(os.path.join(thu_muc_ket_qua, 'ma_tran_nham_lan.png'), dpi=150)
        plt.close()

        ket_qua = {
            'accuracy'   : float(do_chinh_xac),
            'precision'  : precision.tolist(),
            'recall'     : recall.tolist(),
            'f1'         : f1.tolist(),
            'macro_f1'   : float(macro_f1),
            'weighted_f1': float(weighted_f1),
            'auc_roc'    : auc_roc_val,
            'ma_tran_nham_lan': ma_tran.tolist(),
        }
        return ket_qua
