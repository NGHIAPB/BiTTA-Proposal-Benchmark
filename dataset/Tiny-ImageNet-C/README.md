# Tiny-ImageNet-C

Chưa có dữ liệu trong thư mục này (chỉ là scaffold).

## Cấu trúc thư mục cần có
```
Tiny-ImageNet-C/
├── origin/Data/train/<200 thư mục lớp wnid>/...jpg   (ảnh sạch, miền nguồn)
└── corrupted/<tên_corruption>/<severity 1-5>/<wnid>/...jpg
```

## Nguồn dataset trên Kaggle đã xác nhận dùng được
- Ảnh sạch: `akash2sharma/tiny-imagenet` (giữ nguyên cấu trúc `tiny-imagenet-200/train/`)
- Ảnh nhiễu: `luckyhathaway/tiny-imagenet-c`

## Lưu ý quan trọng
- Ảnh 224x224 -> cần `--n_dropouts 2` (không phải 4 mặc định) để tránh CUDA OOM trên
  GPU cá nhân (đã xác nhận qua thực nghiệm trong đề án).
- Nếu chạy trên Kaggle: cache trung gian của `target_train_set` có thể làm đầy đĩa
  20GB working -- xem cơ chế tự động dọn cache đã cài sẵn trong `src/main.py`
  (chỉ kích hoạt khi `conf.args.tgt == "cont"`).
