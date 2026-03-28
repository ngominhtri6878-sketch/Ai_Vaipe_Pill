
echo "============================================================"
echo "  PHÂN LOẠI MỨC ĐỘ NẶNG TÁC DỤNG PHỤ THUỐC"
echo "  Sử dụng VAIPE Dataset (có Bounding Box)"
echo "============================================================"

GPU=0
SEED=42
SO_EPOCH=50
KICH_THUOC_BATCH=32
TY_LE_HOC=0.0001
DUONG_DAN_DU_LIEU="data/vaipe"
DUONG_DAN_NHAN="data/nhan_muc_do.csv"
DUONG_DAN_KET_QUA="results"

# ── THÍ NGHIỆM 1: Baseline (chỉ RGB, không luồng bổ sung) ──
echo ""
echo "[1/4] Chạy Baseline - Chỉ RGB stream..."
python src/phan_loai_tac_dung_phu.py \
    --kien-truc resnet50 \
    --luong-bsung khong \
    --co-che-hop-nhat trung_gian \
    --xu-ly-mat-can-bang focal_loss \
    --duong-dan-du-lieu $DUONG_DAN_DU_LIEU \
    --duong-dan-nhan $DUONG_DAN_NHAN \
    --duong-dan-ket-qua $DUONG_DAN_KET_QUA \
    --so-epoch $SO_EPOCH \
    --kich-thuoc-batch $KICH_THUOC_BATCH \
    --ty-le-hoc $TY_LE_HOC \
    --gpu $GPU \
    --seed $SEED \
    --ten-thi-nghiem "baseline_rgb_focal"

# ── THÍ NGHIỆM 2: + Histogram màu + Early Fusion ──
echo ""
echo "[2/4] Chạy + Màu sắc (Early Fusion)..."
python src/phan_loai_tac_dung_phu.py \
    --kien-truc resnet50 \
    --luong-bsung mau_sac \
    --co-che-hop-nhat som \
    --xu-ly-mat-can-bang focal_loss \
    --duong-dan-du-lieu $DUONG_DAN_DU_LIEU \
    --duong-dan-nhan $DUONG_DAN_NHAN \
    --duong-dan-ket-qua $DUONG_DAN_KET_QUA \
    --so-epoch $SO_EPOCH \
    --kich-thuoc-batch $KICH_THUOC_BATCH \
    --ty-le-hoc $TY_LE_HOC \
    --gpu $GPU \
    --seed $SEED \
    --ten-thi-nghiem "mau_sac_early_focal"

# ── THÍ NGHIỆM 3: + Histogram màu + Intermediate Fusion (CG-IMIF) ──
echo ""
echo "[3/4] Chạy CG-IMIF: Màu sắc + Intermediate Fusion (CHÍNH)..."
python src/phan_loai_tac_dung_phu.py \
    --kien-truc resnet50 \
    --luong-bsung mau_sac \
    --co-che-hop-nhat trung_gian \
    --xu-ly-mat-can-bang focal_loss \
    --focal-gamma 2.0 \
    --focal-alpha 0.25 \
    --duong-dan-du-lieu $DUONG_DAN_DU_LIEU \
    --duong-dan-nhan $DUONG_DAN_NHAN \
    --duong-dan-ket-qua $DUONG_DAN_KET_QUA \
    --so-epoch $SO_EPOCH \
    --kich-thuoc-batch $KICH_THUOC_BATCH \
    --ty-le-hoc $TY_LE_HOC \
    --gpu $GPU \
    --seed $SEED \
    --ten-thi-nghiem "cgimif_mau_sac_trung_gian_focal"

# ── THÍ NGHIỆM 4: Kết hợp (Màu + Biên) + Intermediate Fusion ──
echo ""
echo "[4/4] Chạy Kết hợp (Màu + Biên) + Intermediate Fusion..."
python src/phan_loai_tac_dung_phu.py \
    --kien-truc resnet50 \
    --luong-bsung ket_hop \
    --co-che-hop-nhat trung_gian \
    --xu-ly-mat-can-bang focal_loss \
    --duong-dan-du-lieu $DUONG_DAN_DU_LIEU \
    --duong-dan-nhan $DUONG_DAN_NHAN \
    --duong-dan-ket-qua $DUONG_DAN_KET_QUA \
    --so-epoch $SO_EPOCH \
    --kich-thuoc-batch $KICH_THUOC_BATCH \
    --ty-le-hoc $TY_LE_HOC \
    --gpu $GPU \
    --seed $SEED \
    --ten-thi-nghiem "ket_hop_trung_gian_focal"

echo ""
echo "============================================================"
echo "  TẤT CẢ THÍ NGHIỆM ĐÃ HOÀN TẤT!"
echo "  Kết quả lưu tại: $DUONG_DAN_KET_QUA"
echo "============================================================"
