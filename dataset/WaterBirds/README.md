# WaterBirds

Chưa có dữ liệu trong thư mục này (chỉ là scaffold).

Benchmark tương quan giả (Sagawa et al., 2020): ảnh chim (landbird / waterbird, 2 lớp) ghép lên nền đất / nền nước.
Train: 95% chim đất ở nền đất, chim nước ở nền nước; `val`/`test` cân bằng lại nền -> mô hình "ăn gian" bám vào nền sẽ sai.
Nhóm = `2*y + place` (y: 0 landbird / 1 waterbird; place: 0 land / 1 water) -> LL / LS / SL / SS.

## Dữ liệu
Bản chính thức: `waterbird_complete95_forest2water2.tar.gz` (https://nlp.stanford.edu/data/dro/), giải nén thành
```
dataset/WaterBirds/waterbird_complete95_forest2water2/
    metadata.csv            # img_id,img_filename,y,split,place,place_filename (split 0 train / 1 val / 2 test)
    001.Black_footed_Albatross/*.jpg ...
```
Loader `src/data_loader/WATERBIRDSDataset.py` cũng tự nhận file `*.h5py` (định dạng do `pretrain_waterbirds.py` của DeYO tạo)
nếu có. Trên Kaggle: thêm tập dữ liệu WaterBirds vào Input hoặc bật Internet rồi tải/giải nén về đây.
Cả 7 phương pháp (TENT\*/EATA\*/SAR\*/BiTTA/BiTTA-Proposal/SimATTA/MEMO) đọc chung thư mục này.

## Checkpoint (bắt buộc, tự huấn luyện, 1 file chung)
Huấn luyện ERM trên `train`. **Chạy từ thư mục gốc project** (KHÔNG `cd src`):
```bash
python src/main.py --gpu_idx 0 --dataset waterbirds --method Src --src train --tgt test \
    --model resnet18_pretrained --epoch 20 --seed 0 --log_name log/ --log_prefix pretrain_wb
cp log/waterbirds/Src/src_train/tgt_test/pretrain_wb/cp/cp_last.pth.tar pretrained_weights/waterbirds/cp_last.pth.tar
```
KHÔNG truyền `--lr`. Số epoch là ví dụ. Chỉ cần 1 checkpoint (dùng chung mọi seed, như PACS).

## Setting
Chỉ có 1 domain đích (`test`) -> **chỉ Fully TTA**, với cả 7 phương pháp:
```bash
bash scripts/run_bitta_family.sh bitta_proposal waterbirds fully 0
bash scripts/run_bitta_family.sh simatta        waterbirds fully 0
bash scripts/run_memo_family.sh  memo           waterbirds test  0
```
Báo cáo: độ chính xác theo 4 nhóm (LL/LS/SL/SS), trung bình nhóm (`avg_group`) và nhóm tệ nhất (`worst_group`).
