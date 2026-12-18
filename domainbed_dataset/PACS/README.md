# PACS

Chưa có dữ liệu trong thư mục này (chỉ là scaffold).

## Cấu trúc thư mục cần có (chuẩn `torchvision.ImageFolder`)
```
PACS/
├── art_painting/<7 lớp: dog, elephant, giraffe, guitar, horse, house, person>/...jpg
├── cartoon/<7 lớp>/...jpg
├── photo/<7 lớp>/...jpg      (miền nguồn)
└── sketch/<7 lớp>/...jpg
```

## Nguồn đã xác nhận dùng được
Bản DomainBed "kfold" (đã loại ảnh trùng lặp giữa các domain) — ví dụ dataset
`tranductuankien/domain-generalization-dataset` trên Kaggle, đường dẫn con
`dataset/PACS/kfold/`.

## Checkpoint pretrained
Chỉ có **1 checkpoint dùng chung cả 3/5 seed** (khác CIFAR/Tiny-ImageNet có checkpoint
riêng từng seed) — đặt tại `../../pretrained_weights/pacs/cp_last.pth.tar`.
Nếu chưa có, cần huấn luyện source model qua `--method Src --tgt test` (xem
`src/main.py`).
