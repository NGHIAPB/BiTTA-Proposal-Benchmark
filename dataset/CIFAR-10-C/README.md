# CIFAR-10-C

Dữ liệu `CIFAR-10-C` đã được chuẩn bị sẵn trong `origin/` và `corrupted/` để chạy trực tiếp. Nếu cần tải lại hoặc tạo lại từ đầu, làm theo các bước bên dưới.

## Nguồn dữ liệu gốc

- Ảnh nhiễu (CIFAR-10-C, định dạng `.npy`, 15 corruption x 5 severity): tải từ Zenodo
  — https://zenodo.org/record/2535967 — giải nén vào đây (`dataset/CIFAR-10-C/`, các
  file `<corruption>.npy` + `labels.npy` nằm thẳng ở thư mục gốc, chưa qua xử lý).
- Ảnh sạch (CIFAR-10 gốc, định dạng pickle 5 `data_batch_*` + `test_batch`): tải từ
  https://www.cs.toronto.edu/~kriz/cifar.html, giải nén vào `dataset/cifar-10-batches-py/`.

## Xử lý về định dạng project dùng

```
python src/process_cifar.py cifar-10c   # CHẠY TỪ THƯ MỤC GỐC project (script đọc dataset/CIFAR-10-C và dataset/cifar-10-batches-py theo os.getcwd())
```

Script sẽ đọc 2 nguồn trên và sinh ra cấu trúc thư mục mà `src/data_loader/CIFAR10Dataset.py`
(và các runner khác trong project) mong đợi:

```
CIFAR-10-C/
├── origin/
│   ├── original.npy   # ảnh train gốc (5 batch đã gộp)
│   └── labels.npy
└── corrupted/
    └── severity-<1..5>/
        ├── <corruption>.npy   # vd gaussian_noise.npy, từng file 10000 ảnh
        ├── test.npy           # ảnh test sạch (không bị nhiễu), lặp lại ở mỗi severity
        └── labels.npy
```

## Checkpoint pretrain đi kèm

Checkpoint ResNet-18 (kiểu CIFAR, `--model resnet18`) huấn luyện trên CIFAR-10 sạch
(`pretrained_weights/cifar10/cp_last_<seed>.pth.tar`) cần được train riêng trước khi chạy TTA — xem
`pretrained_weights/README.md`.
