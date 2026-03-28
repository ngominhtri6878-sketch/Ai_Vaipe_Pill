

import os
import cv2
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

# Cho phép đọc JPEG/PNG bị cắt ngắn (truncated) thay vì ném OSError trong DataLoader.
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class BoDuLieuVAIPE(Dataset):
    """
    Dataset VAIPE với bounding box cho phân loại mức độ tác dụng phụ.
    
    Tham số:
        duong_dan   : Thư mục chứa ảnh VAIPE
        file_nhan   : File CSV chứa bounding box + nhãn mức độ tác dụng phụ
        che_do      : 'train', 'val', hoặc 'test'
        su_dung_bbox: Crop ảnh theo bounding box trước khi xử lý
        luong_bsung : Loại đặc trưng bổ sung ('mau_sac', 'bien', 'ket_hop', 'khong')
        kich_thuoc_anh: Kích thước ảnh đầu vào cho mô hình
        tham_so_augment: Các tham số augmentation (None = không augment)
    """

    # Ánh xạ mức độ tác dụng phụ
    TEN_MUC_DO = {
        0: 'Nhẹ (Grade 1)',
        1: 'Trung bình (Grade 2)',
        2: 'Nặng (Grade 3)',
        3: 'Tử vong (Grade 4)'
    }

    def __init__(self, duong_dan, file_nhan, che_do='train',
                 su_dung_bbox=True, luong_bsung='mau_sac',
                 kich_thuoc_anh=224, tham_so_augment=None,
                 thu_muc_anh_pill_base_x=None, giai_han_mau=None):
        """
        thu_muc_anh_pill_base_x:
            Nếu chỉ định (vd data/cg_imif/Pill_Base_X/train), mỗi file .jpg trong thư mục
            thành một mẫu; nhãn + tên thuốc + bbox lấy ngẫu nhiên có kiểm soát từ CSV
            (cùng seed) để gần với phân phối FAERS. Ảnh dùng toàn khung — phù hợp upload web.
        """

        self.duong_dan = duong_dan
        self.che_do = che_do
        self.su_dung_bbox = su_dung_bbox
        self.luong_bsung = luong_bsung
        self.kich_thuoc_anh = kich_thuoc_anh
        self._thu_muc_pill_base_x = thu_muc_anh_pill_base_x
        self._dem_loi_doc_anh = 0
        self._gioi_han_in_loi_anh = 8

        # Tải và lọc dữ liệu theo chế độ
        self.du_lieu = self._tai_du_lieu(file_nhan, che_do)

        if giai_han_mau is not None and int(giai_han_mau) > 0:
            n = min(int(giai_han_mau), len(self.du_lieu))
            if n < len(self.du_lieu):
                self.du_lieu = self.du_lieu.sample(n=n, random_state=42).reset_index(drop=True)
                print(
                    f"  [BoDuLieuVAIPE] Giới hạn tập '{che_do}' còn {n} mẫu (seed=42, chỉ trong RAM — không sửa CSV/ảnh)."
                )

        # Thiết lập các phép biến đổi ảnh
        self.bien_doi_anh = self._tao_bien_doi(che_do, kich_thuoc_anh, tham_so_augment)

        print(f"  [BoDuLieuVAIPE] Chế độ '{che_do}': {len(self.du_lieu)} mẫu")

    @staticmethod
    def _nam_trong_thu_muc_goc(root: Path, path: Path) -> bool:
        try:
            path.resolve().relative_to(root.resolve())
            return True
        except ValueError:
            return False

    def _loc_giu_anh_ton_tai(self, df: pd.DataFrame, root: Path) -> pd.DataFrame:
        """Chỉ giữ dòng CSV có file ảnh tương ứng trong root; thêm cột _path_anh (đường dẫn tuyệt đối)."""
        root = root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Không có thư mục ảnh: {root}")

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ten_thuong_lower_sang_path: dict[str, str] = {}
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                ten_thuong_lower_sang_path.setdefault(p.name.lower(), str(p.resolve()))

        paths: list[str] = []
        indices: list = []
        for idx, row in df.iterrows():
            tf = str(row["ten_file"]).strip()
            if not tf or tf.lower() == "nan":
                continue
            rel = Path(tf)
            cand = (root / rel).resolve()
            path = None
            if self._nam_trong_thu_muc_goc(root, cand) and cand.is_file():
                path = str(cand)
            else:
                base = rel.name
                if base:
                    ck = (root / base).resolve()
                    if self._nam_trong_thu_muc_goc(root, ck) and ck.is_file():
                        path = str(ck)
                    elif base.lower() in ten_thuong_lower_sang_path:
                        path = ten_thuong_lower_sang_path[base.lower()]
            if path:
                paths.append(path)
                indices.append(idx)

        if not indices:
            return df.iloc[[]].copy()
        out = df.loc[indices].copy()
        out["_path_anh"] = paths
        return out.reset_index(drop=True)

    def _tai_du_lieu(self, file_nhan, che_do):
        """Tải và chia dữ liệu train/val/test (70/15/15)"""
        df = pd.read_csv(file_nhan)

        # Đảm bảo các cột cần thiết tồn tại
        cot_can_thiet = ['ten_file', 'muc_do_tac_dung_phu']
        for cot in cot_can_thiet:
            assert cot in df.columns, f"Thiếu cột '{cot}' trong file nhãn!"

        # Làm sạch dữ liệu "trong bộ nhớ", không ghi đè file CSV gốc.
        # Một số file có thể bị chèn header lặp ở giữa.
        df = df[df["ten_file"].astype(str).str.lower() != "ten_file"].copy()
        df["muc_do_tac_dung_phu"] = pd.to_numeric(df["muc_do_tac_dung_phu"], errors="coerce")
        df = df.dropna(subset=["muc_do_tac_dung_phu"]).copy()
        df["muc_do_tac_dung_phu"] = df["muc_do_tac_dung_phu"].astype(int).clip(lower=0, upper=3)

        # Chế độ VAIPE thường: bỏ dòng CSV không có file ảnh (tránh hàng loạt placeholder trắng / spam log).
        if not self._thu_muc_pill_base_x:
            n0 = len(df)
            df = self._loc_giu_anh_ton_tai(df, Path(self.duong_dan))
            n_drop = n0 - len(df)
            if n_drop:
                print(
                    f"  [BoDuLieuVAIPE] Bỏ qua {n_drop} dòng CSV (không có file ảnh khớp ten_file trong "
                    f"{Path(self.duong_dan).resolve()})"
                )
            if len(df) == 0:
                raise FileNotFoundError(
                    "Không còn mẫu hợp lệ: mọi ten_file trong CSV đều không khớp file trong thư mục ảnh. "
                    "Kiểm tra --duong-dan-du-lieu và cột ten_file trong CSV."
                )

        # Một ảnh / file trong Pill_Base_X (hoặc thư mục tương tự), nhãn theo mẫu từ CSV
        if self._thu_muc_pill_base_x:
            root = Path(self._thu_muc_pill_base_x)
            if not root.is_dir():
                raise FileNotFoundError(f"Không có thư mục ảnh Pill: {root.resolve()}")
            pill_files = sorted(root.glob("*.jpg")) + sorted(root.glob("*.JPG"))
            pill_files = [p for p in pill_files if p.is_file()]
            if not pill_files:
                raise FileNotFoundError(f"Không tìm thấy .jpg trong {root.resolve()}")
            rng = np.random.default_rng(42)
            j_idx = rng.integers(0, len(df), size=len(pill_files))
            records = []
            for p, j in zip(pill_files, j_idx):
                r = df.iloc[int(j)]
                rec = {
                    "ten_file": p.name,
                    "muc_do_tac_dung_phu": int(r["muc_do_tac_dung_phu"]),
                    "ten_thuoc": r.get("ten_thuoc", "unknown"),
                }
                for bx in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"):
                    if bx in r.index:
                        rec[bx] = r[bx]
                records.append(rec)
            df = pd.DataFrame.from_records(records)
            self.duong_dan = str(root.resolve())

        # Chia tập có xét theo lớp để hạn chế mất lớp hiếm.
        rng = np.random.default_rng(42)
        chi_so_train, chi_so_val, chi_so_test = [], [], []
        for nhan, df_nhan in df.groupby("muc_do_tac_dung_phu"):
            idx = df_nhan.index.to_numpy(copy=True)
            rng.shuffle(idx)

            n = len(idx)
            if n <= 2:
                # Lớp quá ít: ưu tiên cho train, phần còn lại đẩy val/test
                n_train = max(1, n - 1)
                n_val = 0 if n <= 1 else 1
            else:
                n_train = max(1, int(round(0.70 * n)))
                n_val = int(round(0.15 * n))
                if n_train + n_val >= n:
                    n_val = max(0, n - n_train - 1)

            chi_so_train.extend(idx[:n_train].tolist())
            chi_so_val.extend(idx[n_train:n_train + n_val].tolist())
            chi_so_test.extend(idx[n_train + n_val:].tolist())

        if che_do == "train":
            df_chia = df.loc[chi_so_train].sample(frac=1.0, random_state=42).reset_index(drop=True)
        elif che_do == "val":
            df_chia = df.loc[chi_so_val].sample(frac=1.0, random_state=42).reset_index(drop=True)
        else:  # test
            df_chia = df.loc[chi_so_test].sample(frac=1.0, random_state=42).reset_index(drop=True)

        return df_chia

    def _tao_bien_doi(self, che_do, kich_thuoc, tham_so_augment):
        """Tạo pipeline biến đổi ảnh"""
        trung_binh = [0.485, 0.456, 0.406]  # ImageNet mean
        do_lech    = [0.229, 0.224, 0.225]  # ImageNet std

        bien_doi = []

        # Resize về kích thước chuẩn
        bien_doi.append(transforms.Resize((kich_thuoc, kich_thuoc)))

        # Augmentation chỉ áp dụng cho tập train
        if che_do == 'train' and tham_so_augment:
            if tham_so_augment.get('random_flip', False):
                bien_doi.append(transforms.RandomHorizontalFlip(p=0.5))
                bien_doi.append(transforms.RandomVerticalFlip(p=0.3))

            if tham_so_augment.get('random_rotate', 0):
                goc = tham_so_augment['random_rotate']
                bien_doi.append(transforms.RandomRotation(degrees=goc))

            if tham_so_augment.get('color_jitter', 0):
                do_bien_doi = tham_so_augment['color_jitter']
                bien_doi.append(transforms.ColorJitter(
                    brightness=do_bien_doi,
                    contrast=do_bien_doi,
                    saturation=do_bien_doi,
                    hue=do_bien_doi * 0.5
                ))

            if tham_so_augment.get('random_crop', False):
                bien_doi.append(transforms.RandomCrop(
                    size=kich_thuoc,
                    padding=int(kich_thuoc * 0.1)
                ))

        # Chuẩn hóa bắt buộc
        bien_doi.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=trung_binh, std=do_lech)
        ])

        return transforms.Compose(bien_doi)

    def _tai_va_crop_anh(self, hang):
        """
        Tải ảnh và crop theo bounding box VAIPE.
        
        VAIPE cung cấp bbox ở định dạng: (x, y, width, height)
        - x, y: tọa độ góc trên trái của bbox
        - width, height: kích thước bbox
        """
        path_gan = hang.get("_path_anh")
        if path_gan is not None and not (isinstance(path_gan, float) and pd.isna(path_gan)):
            duong_dan_anh = str(path_gan)
        else:
            duong_dan_anh = os.path.join(self.duong_dan, hang["ten_file"])

        # Worker DataLoader (Windows spawn): bật cờ tại chỗ; load đầy đủ pixel trong try.
        ImageFile.LOAD_TRUNCATED_IMAGES = True

        # Tải ảnh bằng PIL (tương thích với torchvision)
        try:
            with Image.open(duong_dan_anh) as im:
                im.load()
                anh = im.convert("RGB")
        except (FileNotFoundError, OSError, ValueError) as e:
            self._dem_loi_doc_anh += 1
            if self._dem_loi_doc_anh <= self._gioi_han_in_loi_anh:
                print(f"  [!] Không đọc được ảnh ({type(e).__name__}): {duong_dan_anh}")
            elif self._dem_loi_doc_anh == self._gioi_han_in_loi_anh + 1:
                print("  [!] (Ẩn thêm cảnh báo đọc ảnh lỗi; kiểm tra file/ổ đĩa.)")
            anh = Image.new("RGB", (224, 224), color=(255, 255, 255))
            return anh

        # Crop theo bounding box nếu được yêu cầu
        if self.su_dung_bbox and 'bbox_x' in hang:
            x = int(hang.get('bbox_x', 0))
            y = int(hang.get('bbox_y', 0))
            w = int(hang.get('bbox_w', anh.width))
            h = int(hang.get('bbox_h', anh.height))

            # Đảm bảo bbox trong giới hạn ảnh
            x = max(0, x)
            y = max(0, y)
            x2 = min(anh.width,  x + w)
            y2 = min(anh.height, y + h)

            # Thêm padding nhỏ quanh bbox để giữ context
            padding = int(min(w, h) * 0.05)
            x  = max(0, x  - padding)
            y  = max(0, y  - padding)
            x2 = min(anh.width,  x2 + padding)
            y2 = min(anh.height, y2 + padding)

            # Crop ảnh
            if x2 > x and y2 > y:
                anh = anh.crop((x, y, x2, y2))

        return anh

    def _trich_xuat_histogram_mau(self, anh_pil):
        """
        Trích xuất histogram màu từ ảnh thuốc viên.
        Kế thừa từ CG-IMIF: dùng histogram HSV thay vì RGB
        để ổn định hơn trước thay đổi ánh sáng.
        
        Đầu ra: vector đặc trưng 128 chiều
        - 64 bins: kênh Hue (màu sắc)
        - 32 bins: kênh Saturation (độ bão hòa)
        - 32 bins: kênh Value (độ sáng)
        """
        # Chuyển sang numpy và HSV
        anh_np = np.array(anh_pil.resize((64, 64)))
        anh_hsv = cv2.cvtColor(anh_np, cv2.COLOR_RGB2HSV)

        # Tính histogram cho từng kênh
        hist_h = cv2.calcHist([anh_hsv], [0], None, [64], [0, 180]).flatten()
        hist_s = cv2.calcHist([anh_hsv], [1], None, [32], [0, 256]).flatten()
        hist_v = cv2.calcHist([anh_hsv], [2], None, [32], [0, 256]).flatten()

        # Chuẩn hóa L1 từng histogram
        hist_h = hist_h / (hist_h.sum() + 1e-8)
        hist_s = hist_s / (hist_s.sum() + 1e-8)
        hist_v = hist_v / (hist_v.sum() + 1e-8)

        # Ghép lại thành vector đặc trưng 128 chiều
        dac_trung = np.concatenate([hist_h, hist_s, hist_v])
        return torch.tensor(dac_trung, dtype=torch.float32)

    def _trich_xuat_bien(self, anh_pil):
        """
        Trích xuất đặc trưng biên (edge) bằng Canny.
        Đầu ra: ảnh biên flatten thành vector 64x64 = 4096 chiều,
                sau đó nén xuống 128 chiều bằng average pooling.
        """
        anh_xam = np.array(anh_pil.convert('L').resize((64, 64)))
        anh_bien = cv2.Canny(anh_xam, threshold1=50, threshold2=150)

        # Chuẩn hóa và chuyển thành tensor
        anh_bien = anh_bien.astype(np.float32) / 255.0

        # Chia thành 128 vùng 8x8, lấy giá trị trung bình
        dac_trung = []
        buoc = 8
        for i in range(0, 64, buoc):
            for j in range(0, 64, buoc):
                vung = anh_bien[i:i+buoc, j:j+buoc]
                dac_trung.append(vung.mean())

        return torch.tensor(dac_trung, dtype=torch.float32)

    def __len__(self):
        return len(self.du_lieu)

    def __getitem__(self, chi_so):
        """
        Trả về một mẫu dữ liệu.
        
        Returns:
            dict chứa:
                'anh'      : Tensor ảnh [3, H, W]
                'nhan'     : Nhãn mức độ tác dụng phụ (0-3)
                'dac_trung_bo': Tensor đặc trưng bổ sung [128] (nếu có)
                'ten_thuoc': Tên thuốc (string)
        """
        hang = self.du_lieu.iloc[chi_so]

        # 1. Tải và crop ảnh theo bbox
        anh_goc = self._tai_va_crop_anh(hang)

        # 2. Áp dụng biến đổi ảnh
        anh_tensor = self.bien_doi_anh(anh_goc)

        # 3. Lấy nhãn mức độ tác dụng phụ
        nhan = int(hang['muc_do_tac_dung_phu'])

        # 4. Trích xuất đặc trưng bổ sung (luồng Y trong M = X + Y + Z)
        dac_trung_bo = None
        if self.luong_bsung == 'mau_sac':
            dac_trung_bo = self._trich_xuat_histogram_mau(anh_goc)
        elif self.luong_bsung == 'bien':
            dac_trung_bo = self._trich_xuat_bien(anh_goc)
        elif self.luong_bsung == 'ket_hop':
            hist_mau = self._trich_xuat_histogram_mau(anh_goc)
            dac_trung_bien = self._trich_xuat_bien(anh_goc)
            dac_trung_bo = torch.cat([hist_mau, dac_trung_bien])

        # Tạo kết quả trả về
        mau = {
            'anh': anh_tensor,
            'nhan': torch.tensor(nhan, dtype=torch.long),
            'ten_thuoc': hang.get('ten_thuoc', 'unknown'),
            'ten_file': hang['ten_file']
        }

        if dac_trung_bo is not None:
            mau['dac_trung_bo'] = dac_trung_bo

        return mau

    def lay_phan_phoi_nhan(self):
        """Trả về phân phối số lượng mẫu theo từng nhãn"""
        so_luong = []
        for i in range(len(self.TEN_MUC_DO)):
            so_luong.append((self.du_lieu['muc_do_tac_dung_phu'] == i).sum())
        return so_luong

    def lay_trong_so_can_bang(self):
        """Tính trọng số cho Weighted Sampler (xử lý mất cân bằng)"""
        phan_phoi = np.array(self.lay_phan_phoi_nhan(), dtype=np.float64)
        trong_so_lop = 1.0 / (phan_phoi + 1e-8)

        trong_so_mau = []
        for _, hang in self.du_lieu.iterrows():
            nhan = int(hang['muc_do_tac_dung_phu'])
            trong_so_mau.append(trong_so_lop[nhan])

        return torch.tensor(trong_so_mau, dtype=torch.double)
