import argparse
import csv
import os
from collections import Counter

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class FocalLoss(nn.Module):
    """
    Focal Loss cho phân loại đa lớp với dữ liệu mất cân bằng.
    """

    def __init__(self, alpha=0.25, gamma=2.0, trong_so_lop=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if trong_so_lop is not None:
            phan_phoi = np.array(trong_so_lop, dtype=np.float32)
            alpha_tu_dong = phan_phoi.sum() / (len(phan_phoi) * phan_phoi + 1e-8)
            alpha_tu_dong = alpha_tu_dong / alpha_tu_dong.sum()
            self.alpha = torch.tensor(alpha_tu_dong, dtype=torch.float32)
            print(f"Alpha Focal Loss tu dong: {alpha_tu_dong.round(3)}")
        elif isinstance(alpha, (list, np.ndarray)):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = alpha

    def forward(self, logits, nhan):
        xac_suat = torch.softmax(logits, dim=1)
        batch_size = logits.shape[0]
        xac_suat_dung = xac_suat[torch.arange(batch_size, device=logits.device), nhan]
        focal_term = (1.0 - xac_suat_dung) ** self.gamma
        ce_mat_mat = nn.functional.cross_entropy(logits, nhan, reduction="none")

        if isinstance(self.alpha, torch.Tensor):
            alpha_tensor = self.alpha.to(logits.device)
            alpha_t = alpha_tensor[nhan]
        else:
            alpha_t = self.alpha

        focal_mat_mat = alpha_t * focal_term * ce_mat_mat
        if self.reduction == "mean":
            return focal_mat_mat.mean()
        return focal_mat_mat.sum()


class DuLieuVAIPE(Dataset):
    """
    CSV yeu cau cac cot:
    image_path,xmin,ymin,xmax,ymax,muc_do
    """

    def __init__(self, csv_path, kich_thuoc_anh=128):
        self.kich_thuoc_anh = kich_thuoc_anh
        self.mau_du_lieu = []
        self.nhan_so = []
        self.nhan_map = {}

        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {"image_path", "xmin", "ymin", "xmax", "ymax", "muc_do"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError(
                    "CSV thieu cot. Can: image_path,xmin,ymin,xmax,ymax,muc_do"
                )

            for row in reader:
                nhan_text = row["muc_do"].strip()
                if nhan_text not in self.nhan_map:
                    self.nhan_map[nhan_text] = len(self.nhan_map)

                self.mau_du_lieu.append(
                    {
                        "image_path": row["image_path"].strip(),
                        "xmin": int(float(row["xmin"])),
                        "ymin": int(float(row["ymin"])),
                        "xmax": int(float(row["xmax"])),
                        "ymax": int(float(row["ymax"])),
                        "nhan_text": nhan_text,
                    }
                )

        for item in self.mau_du_lieu:
            self.nhan_so.append(self.nhan_map[item["nhan_text"]])

    def __len__(self):
        return len(self.mau_du_lieu)

    def __getitem__(self, idx):
        item = self.mau_du_lieu[idx]
        duong_dan = item["image_path"]
        if not os.path.exists(duong_dan):
            raise FileNotFoundError(f"Khong tim thay anh: {duong_dan}")

        with Image.open(duong_dan) as im:
            im = im.convert("RGB")
            w, h = im.size

            xmin = max(0, min(item["xmin"], w - 1))
            ymin = max(0, min(item["ymin"], h - 1))
            xmax = max(xmin + 1, min(item["xmax"], w))
            ymax = max(ymin + 1, min(item["ymax"], h))

            crop = im.crop((xmin, ymin, xmax, ymax))
            crop = crop.resize((self.kich_thuoc_anh, self.kich_thuoc_anh))
            arr = np.asarray(crop, dtype=np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))
            x = torch.tensor(arr, dtype=torch.float32)

        y = torch.tensor(self.nhan_so[idx], dtype=torch.long)
        return x, y, duong_dan


class MangCNNPhanLoai(nn.Module):
    def __init__(self, so_lop):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, so_lop),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def tao_sampler_theo_mat_can_bang(nhan_so):
    dem = Counter(nhan_so)
    trong_so_tung_lop = {lop: 1.0 / so_luong for lop, so_luong in dem.items()}
    trong_so_mau = [trong_so_tung_lop[y] for y in nhan_so]
    return WeightedRandomSampler(
        torch.DoubleTensor(trong_so_mau),
        num_samples=len(trong_so_mau),
        replacement=True,
    )


def huan_luyen(csv_train, epochs=10, batch_size=16, lr=1e-3, model_out="mo_hinh.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = DuLieuVAIPE(csv_train)
    so_lop = len(dataset.nhan_map)
    if so_lop < 2:
        raise ValueError("Can toi thieu 2 lop de huan luyen da lop.")

    sampler = tao_sampler_theo_mat_can_bang(dataset.nhan_so)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)

    model = MangCNNPhanLoai(so_lop=so_lop).to(device)
    dem_lop = Counter(dataset.nhan_so)
    trong_so_lop = [dem_lop[i] for i in range(so_lop)]
    tieu_chi = FocalLoss(trong_so_lop=trong_so_lop).to(device)
    toi_uu = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"So mau train: {len(dataset)}")
    print(f"So lop muc do: {so_lop}")
    print(f"Thiet bi: {device}")

    for ep in range(epochs):
        model.train()
        tong_loss = 0.0
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            toi_uu.zero_grad()
            logits = model(x)
            loss = tieu_chi(logits, y)
            loss.backward()
            toi_uu.step()
            tong_loss += loss.item()

        avg = tong_loss / max(1, len(loader))
        print(f"Epoch {ep + 1}/{epochs} - loss: {avg:.4f}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "nhan_map": dataset.nhan_map,
            "kich_thuoc_anh": dataset.kich_thuoc_anh,
        },
        model_out,
    )
    print(f"Da luu mo hinh tai: {model_out}")


def du_doan_tu_file(model_path, image_path, bbox):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(model_path, map_location=device)
    nhan_map = checkpoint["nhan_map"]
    kich_thuoc_anh = checkpoint.get("kich_thuoc_anh", 128)

    map_nguoc = {v: k for k, v in nhan_map.items()}
    model = MangCNNPhanLoai(so_lop=len(nhan_map)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    xmin, ymin, xmax, ymax = bbox
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        xmin = max(0, min(xmin, w - 1))
        ymin = max(0, min(ymin, h - 1))
        xmax = max(xmin + 1, min(xmax, w))
        ymax = max(ymin + 1, min(ymax, h))
        crop = im.crop((xmin, ymin, xmax, ymax))
        crop = crop.resize((kich_thuoc_anh, kich_thuoc_anh))
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)
        nhan_id = int(torch.argmax(prob, dim=1).item())
        do_tin_cay = float(prob[0, nhan_id].item())

    print(f"Tep anh: {os.path.basename(image_path)}")
    print(f"Muc do du doan: {map_nguoc[nhan_id]} (tin cay={do_tin_cay:.3f})")


def main():
    parser = argparse.ArgumentParser(
        description="Phan loai muc do tac dung phu da lop (khong dung camera)"
    )
    sub = parser.add_subparsers(dest="che_do", required=True)

    p_train = sub.add_parser("train", help="Huan luyen mo hinh tu CSV co bounding box")
    p_train.add_argument("--csv_train", required=True, help="CSV train theo dinh dang yeu cau")
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch_size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--model_out", default="mo_hinh.pt")

    p_pred = sub.add_parser("predict", help="Du doan 1 anh + 1 bounding box")
    p_pred.add_argument("--model_path", required=True)
    p_pred.add_argument("--image_path", required=True)
    p_pred.add_argument("--xmin", type=int, required=True)
    p_pred.add_argument("--ymin", type=int, required=True)
    p_pred.add_argument("--xmax", type=int, required=True)
    p_pred.add_argument("--ymax", type=int, required=True)

    args = parser.parse_args()

    if args.che_do == "train":
        huan_luyen(
            csv_train=args.csv_train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            model_out=args.model_out,
        )
    else:
        du_doan_tu_file(
            model_path=args.model_path,
            image_path=args.image_path,
            bbox=(args.xmin, args.ymin, args.xmax, args.ymax),
        )


if __name__ == "__main__":
    main()
