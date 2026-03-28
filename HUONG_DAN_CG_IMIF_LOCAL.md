# Tich hop CG-IMIF va train local (khong can tai VAIPE online)

**PowerShell:** Khi copy lenh tu `.md`, **khong** paste dong chi co ba dau backtick (rao khoi code); neu paste nham se loi kieu `The term '``' is not recognized`.

## 1) Da tich hop
- Ma tac gia duoc copy vao: `d:\files\third_party\cg_imif`
- Dataset config da duoc sua de doc du lieu local qua bien moi truong `CG_IMIF_DATA_ROOT`
- Them dataset key moi: `pill_local_x_multistream_true_norm`

## 2) Chuyen du lieu local sang format CG-IMIF
Chay:

```powershell
python d:\files\cg_imif_prepare_local_dataset.py
```

Sinh ra:
- `d:\files\data\cg_imif\Pill_Base_X\train\*.jpg`
- `d:\files\data\cg_imif\Pill_Base_X\test\*.jpg`
- `d:\files\data\cg_imif\Pill_Base_X\train.txt`
- `d:\files\data\cg_imif\Pill_Base_X\test.txt`

## 3) Moi truong Python (bat buoc doc)

**Neu dung `d:\files\ai_env` (Python 3.14) ma gap:**
`ModuleNotFoundError: No module named 'torch.sparse'`  
→ Cai torch trong `ai_env` dang hong / khong tuong thich. **Dung `ai_env_cuda311`** thay the.

Script `cg_imif_train_local.py` **mac dinh** goi:
`d:\files\ai_env_cuda311\Scripts\python.exe` (neu thu muc ton tai).

**Chay ro rang (khuyen nghi):**
```powershell
d:\files\ai_env_cuda311\Scripts\python.exe d:\files\cg_imif_train_local.py --nepochs 50 --num_tasks 2 --batch_size 16 --gpu 0 --num_exemplars_per_class 4 --lucir_k 1
```

Hoac chi dinh:
```powershell
python d:\files\cg_imif_train_local.py --python_exe d:\files\ai_env_cuda311\Scripts\python.exe --nepochs 50 --num_tasks 2 --batch_size 16 --gpu 0 --num_exemplars_per_class 4 --lucir_k 1
```

**Tang toc (khong sua third_party / data):** `--gpu 0`; tang `--batch_size` neu VRAM con du. **Windows:** mac dinh `--num_workers 0` (da luong doc anh thuong khong nhanh hon). **Linux:** co the thu `--num_workers 4`. Thu muc `tests/` khong duoc train script import — khong lam cham CG-IMIF.

## 4) Train nhanh (smoke test)
```powershell
d:\files\ai_env_cuda311\Scripts\python.exe d:\files\cg_imif_train_local.py --nepochs 1 --num_tasks 2 --batch_size 8 --gpu -1 --num_exemplars_per_class 1 --lucir_k 1
```

Ket qua luu tai:
- `d:\files\results\cg_imif\seed42\pill_local_x_multistream_true_norm_lucir_multistream_histo`

## 5) Train day du hon (GPU)
```powershell
d:\files\ai_env_cuda311\Scripts\python.exe d:\files\cg_imif_train_local.py --nepochs 50 --num_tasks 2 --batch_size 16 --gpu 0 --num_exemplars_per_class 4 --lucir_k 1
```

## 5b) Demo ~5 phut, **5 epoch**
> **CG-IMIF** (`cg_imif_train_local.py`) doc **full** Pill_Base_X: 5 epoch tren laptop GPU **co the van >5 phut**. De demo chac chan trong ~5 phut + dung 5 epoch, dung `phan_loai_tac_dung_phu.py` voi `--giai-han-mau-*` trong `BAO_CAO_DE_TAI_40.md` muc 3.

```powershell
$env:PYTHONIOENCODING='utf-8'
d:\files\ai_env_cuda311\Scripts\python.exe d:\files\cg_imif_train_local.py --nepochs 5 --num_tasks 2 --batch_size 24 --gpu 0 --num_exemplars_per_class 1 --lucir_k 1 --num_workers 0
```

## 6) Luu y
- Du lieu hien tai mat can bang manh (lop nang chiem da so), nen metric co the dao dong.
- Neu mot lop co it hon `--num_exemplars_per_class` mau train, code se **tu giam** so exemplar theo lop (in WARNING), hoac ban giam tham so xuong `1` neu muon dong nhat.
- Thu muc ket qua da ton tai: xoa hoac doi ten `d:\files\results\cg_imif\seed42\pill_local_x_multistream_true_norm_lucir_multistream_histo` neu muon chay lai sach log.
