# HUONG_DAN_CHAY

## 1) Chuan bi moi truong

```powershell
cd d:\files
.\ai_env\Scripts\Activate.ps1
```

Neu gap loi script policy tren PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\ai_env\Scripts\Activate.ps1
```

## 2) Chuan bi nhan severity cho de tai 40

### Cach nhanh (khuyen nghi)

Tao CSV train moi, khong ghi de file goc:

```powershell
python chuan_bi_du_lieu_topic40.py
```

Ket qua:
- Tao `data/nhan_muc_do_topic40.csv`
- Lam sach header loi trong CSV
- Dam bao co du 4 lop (0,1,2,3)
- Khong sua `data/nhan_muc_do.csv`

### Cach day du tu FAERS/AEOLUS

1. Build severity mapping:
```powershell
python build_severity_from_aeolus.py
```

2. Cap nhat CSV bang mapping:
```powershell
python generate_class_order.py --severity-json severity_mapping.json --input-csv data/nhan_muc_do.csv --output-csv data/nhan_muc_do_topic40.csv
```

## 3) Huan luyen mo hinh (multi-class + imbalance)

Lenh khuyen nghi:

```powershell
python phan_loai_tac_dung_phu.py --duong-dan-nhan "data/nhan_muc_do_topic40.csv" --xu-ly-mat-can-bang oversampling
```

Tuy chon thuong dung:
- `--so-epoch 20`
- `--kich-thuoc-batch 16`
- `--gpu -1` (bat buoc dung CPU)
- `--xu-ly-mat-can-bang focal_loss|class_weight|oversampling|smote`

## 4) Kiem tra ket qua sau train

Trong `results/<ten_thi_nghiem>/` can co:
- `mo_hinh_tot_nhat.pth`
- `cau_hinh.json`
- `ket_qua_test.json`
- `ma_tran_nham_lan.png`
- `lich_su_huan_luyen.png`

Chi so can xem nhanh:
- `macro_f1` (uu tien cho bai toan mat can bang)
- `weighted_f1`
- ma tran nham lan (lop 3 co duoc du doan hay khong)

## 5) Chay ung dung web

```powershell
python ung_dung_web.py
```

Mo trinh duyet: <http://localhost:5000>

## 6) Loi thuong gap va cach xu ly

### Loi invalid choice cua `--xu-ly-mat-can-bang`

Nguyen nhan: copy/paste dinh them text xuong dong (vi du dính `mo_hinh_tot_nhat.pth`).

Cach xu ly: go lai lenh 1 dong duy nhat.

### Loi Unicode tren Windows console

```powershell
$env:PYTHONUTF8=1
```

Sau do chay lai lenh train.

### GPU hien co nhung van chay CPU

Kiem tra:
- da cai dung ban PyTorch CUDA chua
- driver NVIDIA co ho tro CUDA khong
- neu chua san sang thi dung tam `--gpu -1`

## 7) Pipeline tom tat de tai 40

FAERS/AEOLUS -> `severity_mapping.json` -> gan nhan cho VAIPE -> train DNN da lop (4 muc) voi imbalance handling -> suy luan tren web.
