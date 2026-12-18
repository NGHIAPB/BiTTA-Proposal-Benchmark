# CIFAR-100-C

Chưa có dữ liệu trong thư mục này (chỉ là scaffold). Cấu trúc và cách lấy giống hệt
CIFAR-10-C (xem `../CIFAR-10-C/README.md`), chỉ khác ở `num_class=100` và cần
`cifar-100-python/` (định dạng pickle) làm miền nguồn.

Xử lý: `python src/process_cifar.py cifar-100c   # chạy từ thư mục gốc project (đọc dataset/CIFAR-100-C và dataset/cifar-100-python)`
