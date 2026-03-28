# Bao cao de tai 40

## Muc tieu

Phan loai muc do nang tac dung phu theo de tai:
- Dataset nguon nguy co: FAERS/AEOLUS
- Mo hinh: Deep Neural Networks
- Xu ly mat can bang lop
- Bai toan: Multi-class severity classification (4 lop)

## Pipeline du lieu

1. FAERS/AEOLUS -> `severity_mapping.json`
   - Script: `build_severity_from_aeolus.py`
2. Gan nhan severity vao du lieu anh thuoc VAIPE
   - Script: `generate_class_order.py` hoac `chuan_bi_du_lieu_topic40.py`
3. Train mo hinh phan loai da lop tren VAIPE da gan nhan
   - Script: `phan_loai_tac_dung_phu.py`

## Cac dieu chinh da thuc hien

- Lam sach CSV ngay trong DataLoader (loai bo header chen giua, ep nhan ve so 0..3) ma khong ghi de file goc.
- Chia train/val/test co xet theo lop de giam nguy co mat lop hiem.
- Bat imbalance handling thuc su trong train loader:
  - `oversampling` va `smote` dung `WeightedRandomSampler`.
- Tao script chuan bi du lieu rieng:
  - `chuan_bi_du_lieu_topic40.py`
  - Tao file dau ra mac dinh: `data/nhan_muc_do_topic40.csv`
  - Khong sua file goc `data/nhan_muc_do.csv`.

## Tap test danh gia cuoi (de tai 40 — hold-out co dinh)

**Ten goi trong bao cao:** *Tập test Topic40 (hold-out cố định)* — tập mẫu được tách **một lần** từ `data/nhan_muc_do_topic40.csv` (cùng pipeline FAERS/AEOLUS), **không dùng để huấn luyện** và **không dùng để chỉnh siêu tham số** sau khi đã cố định quy trình.

**Cach tao trong code:** `BoDuLieuVAIPE` (`bo_du_lieu_vaipe.py`) chia theo lớp (stratified), tỉ lệ mục tiêu **70% train / 15% val / 15% test**, `random_state=42`. Che do `test` trong DataLoader tuong ung tap nay.

**Pham vi bao cao theo yeu cau de tai:** chi can **huan luyen mo hinh** (hoc tren train, val dung cho early stopping / dieu chinh trong qua trinh huan luyen trong `phan_loai_tac_dung_phu.py`) va **bao cao ket qua tren tap test Topic40** (accuracy, confusion matrix, F1 theo lop, v.v.). Day la danh gia tren **mot tap test hold-out co dinh**, du cho bai toan mo rong thong ke (bootstrap, nhieu seed, tap test ngoai bo) co the bo sung sau neu can.

**Luu y:** Phan CG-IMIF (`data/cg_imif/Pill_Base_X`, `train.txt`/`test.txt`) la pipeline rieng; muc nay chi dinh nghia tap test cho nhanh **severity 4 lop + `phan_loai_tac_dung_phu.py` + CSV topic40**.

## Rang buoc du lieu bao ve

Nhom dong 203-215 trong `data/nhan_muc_do.csv` va cac anh tuong ung duoc coi la nhom bao ve.
Quy trinh moi khong chinh sua file goc va khong can thay doi anh goc.

## Cach chay de phuc vu de tai 40

**PowerShell (loi `The term ... is not recognized` voi ky tu backtick):** Khi copy tu file `.md`, chi paste **cac dong lenh**; **khong** paste dong mo/ket khoi code (thuong la mot dong gom **ba dau backtick**). Paste nham dong do sau lenh se bi PowerShell coi la lenh va loi.

1. Chuan bi CSV train:
   - `python chuan_bi_du_lieu_topic40.py`
2. Huan luyen + danh gia (ket qua bao cao tren *Tập test Topic40* sau khi chay xong):
   - Day du: `python phan_loai_tac_dung_phu.py --duong-dan-nhan "data/nhan_muc_do_topic40.csv" --xu-ly-mat-can-bang oversampling --thu-muc-anh-pill-base-x "data/cg_imif/Pill_Base_X/train"`
   - **Tang toc (chi tham so / code ngoai `ung_dung_web.py`, khong doi data):** dung GPU `--gpu 0` thay vi CPU; tang `--kich-thuoc-batch` (vd 32) neu VRAM du; tren **Linux** co the thu `--so-worker 4`; tren **Windows** nhieu khi `--so-worker 0` nhanh hon (spawn worker). Phien ban hien tai bat `cudnn.benchmark` khi co CUDA (anh dau vao co kich thuoc co dinh). Thu muc `tests/` khong tham gia pipeline train.
   - Rut gon (smoke test), PowerShell:
```powershell
cd D:\files
$env:PYTHONIOENCODING='utf-8'
d:\files\ai_env_cuda311\Scripts\python.exe phan_loai_tac_dung_phu.py `
  --duong-dan-nhan "data/nhan_muc_do_topic40.csv" `
  --xu-ly-mat-can-bang oversampling `
  --thu-muc-anh-pill-base-x "data/cg_imif/Pill_Base_X/train" `
  --so-epoch 10 `
  --kich-thuoc-batch 16 `
  --so-worker 0 `
  --gpu -1 `
  --kien-nhan-dung-som 3 `
  --ten-thi-nghiem pill_base_x_train_nhe_10ep
```

3. Demo ~5 phut, **dung 5 epoch** (khong sua file trong `data/`): voi ~10k mau + ResNet50, **mot epoch day du da lau**; can `--giai-han-mau-*` de con ~vai tram batch/epoch. `--luong-bsung khong` giam them thoi gian (bo histogram phu).

**Mot dong (an toan khi copy, khong co dong tiep theo la rao markdown):** chay trong `D:\files` sau `cd D:\files` neu can.

```
d:\files\ai_env_cuda311\Scripts\python.exe phan_loai_tac_dung_phu.py --duong-dan-nhan "data/nhan_muc_do_topic40.csv" --xu-ly-mat-can-bang oversampling --thu-muc-anh-pill-base-x "data/cg_imif/Pill_Base_X/train" --so-epoch 5 --kien-nhan-dung-som 5 --giai-han-mau-train 1024 --giai-han-mau-val 256 --giai-han-mau-test 512 --luong-bsung khong --kich-thuoc-batch 32 --so-worker 0 --gpu 0 --ten-thi-nghiem demo_5phut_5epoch
```

Nhieu dong (dung lai sau dong `--ten-thi-nghiem demo_5phut_5epoch`; khong copy them dong ket thuc khoi markdown):

```powershell
cd D:\files
$env:PYTHONIOENCODING='utf-8'
d:\files\ai_env_cuda311\Scripts\python.exe phan_loai_tac_dung_phu.py `
  --duong-dan-nhan "data/nhan_muc_do_topic40.csv" `
  --xu-ly-mat-can-bang oversampling `
  --thu-muc-anh-pill-base-x "data/cg_imif/Pill_Base_X/train" `
  --so-epoch 5 `
  --kien-nhan-dung-som 5 `
  --giai-han-mau-train 1024 `
  --giai-han-mau-val 256 `
  --giai-han-mau-test 512 `
  --luong-bsung khong `
  --kich-thuoc-batch 32 `
  --so-worker 0 `
  --gpu 0 `
  --ten-thi-nghiem demo_5phut_5epoch
```

## Ghi chu hoc thuat

Luong du lieu anh huan luyen la VAIPE da duoc gan nhan muc do tu pipeline FAERS/AEOLUS.
Nhu vay mo ta de tai duoc khop theo cau truc:
FAERS (nguon tri thuc severity) -> mapping nhan -> VAIPE image classification.
