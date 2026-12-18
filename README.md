# TTA-Proposal-Benchmark

Benchmark test-time adaptation (TTA) cho đề án tốt nghiệp "Proposal cho BiTTA": so sánh **BiTTA-Proposal**
với BiTTA gốc, 4 phương pháp TTA khác được chạy ở chế độ **có binary feedback** (TENT\*, EATA\*, SAR\*, SimATTA), và
1 phương pháp **không dùng feedback** (MEMO), cùng một backbone **ResNet-18**.

## Kịch bản thực nghiệm

**Phương pháp** (7): TENT\*, EATA\*, SAR\*, BiTTA, BiTTA-Proposal, MEMO, SimATTA.
(\* = phiên bản có binary feedback `--enable_bitta`, tương ứng biến thể "B" trong Table 1 của paper BiTTA. SimATTA cũng
dùng phản hồi nhị phân nhưng tích hợp sẵn trong thuật toán — không qua `--enable_bitta`, xem `learner/simatta.py`.
Chỉ MEMO **không** dùng binary feedback.)

| Setting | Dataset | Phương pháp | Model |
|---|---|---|---|
| **Continuous** | CIFAR-10-C, CIFAR-100-C, Tiny-ImageNet-C, PACS | TENT\*, EATA\*, SAR\*, BiTTA, BiTTA-Proposal, **SimATTA** | `resnet18` (CIFAR-C) · `resnet18_pretrained` (Tiny-ImageNet-C, PACS) |
| **Mixed shift** | CIFAR-10-C, PACS | như Continuous (gồm SimATTA) | như trên |
| **Fully TTA** | CIFAR-10-C, CIFAR-100-C, Tiny-ImageNet-C, PACS, ImageNet-R, ColoredMNIST, **WaterBirds** | **cả 7 phương pháp** (gồm MEMO, SimATTA) | như trên; ImageNet-R, ColoredMNIST, WaterBirds: `resnet18_pretrained` |

- **MEMO chỉ chạy Fully TTA**: thuật toán episodic (nạp lại checkpoint gốc trước *mỗi* ảnh test) nên không có trạng thái để
  "liên tục" mang qua các domain — Continuous/Mixed không có nghĩa với MEMO.
- **WaterBirds chỉ chạy Fully TTA** (1 domain đích `test`), với cả 7 phương pháp; báo cáo thêm độ chính xác theo 4 nhóm
  (LL/LS/SL/SS), trung bình nhóm và nhóm tệ nhất.
- **SimATTA chạy cả 3 setting**, trên đúng các dataset của kịch bản (Continuous: 4, Mixed: 2, Fully: 7) — dùng chung
  entrypoint `src/main.py`/`scripts/run_bitta_family.sh` với TENT\*/EATA\*/SAR\*/BiTTA (không cần runner riêng).

Số run (3 seed; PACS 5 seed): nhóm BiTTA (6 phương pháp, gồm SimATTA) Continuous 84 + Mixed 48 + Fully 138 = **270**;
MEMO (Fully) **23** → tổng **293** run (Fully mỗi run gồm nhiều corruption/domain chạy nối tiếp).
Model **không** phải trục độc lập: do dataset quyết định (`resnet18` là ResNet-18 kiểu CIFAR, chỉ hợp ảnh 32×32).

| Phương pháp | Nguồn |
|---|---|
| TENT | Wang et al., ICLR 2021 |
| EATA | Niu et al., ICML 2022 |
| SAR | Niu et al., ICLR 2023 |
| BiTTA | Lee et al., ICML 2025 |
| BiTTA-Proposal (C1 + C4) | Đóng góp của đề án |
| MEMO | Zhang et al., NeurIPS 2022 |
| SimATTA | Gui et al., ICLR 2024 |

## Mục lục

- [Cấu trúc project](#cấu-trúc-project)
- [Cài đặt](#cài-đặt)
- [Chuẩn bị dữ liệu và checkpoint](#chuẩn-bị-dữ-liệu-và-checkpoint)
- [Cách chạy](#cách-chạy)
- [Ba setting được cài đặt như thế nào](#ba-setting-được-cài-đặt-như-thế-nào)
- [Ghi chú kỹ thuật](#ghi-chú-kỹ-thuật)
- [Mở rộng project](#mở-rộng-project)
- [License / nguồn gốc code](#license--nguồn-gốc-code)
- [Trạng thái kiểm chứng](#trạng-thái-kiểm-chứng)

## Cấu trúc project

```
TTA-Proposal-Benchmark/
├── configs/
│   ├── methods/                   # siêu tham số từng phương pháp (tent/eata/sar/bitta_*/simatta/memo.yaml)
│   ├── datasets/                  # thiết lập từng dataset (7 file .yaml)
│   └── settings/                  # 3 setting: continuous / mixed_shift / fully_tta
├── src/
│   ├── main.py                    # entrypoint duy nhất (TENT/EATA/SAR/BiTTA/SimATTA + huấn luyện nguồn --method Src)
│   ├── conf.py                    # cấu hình dataset (opt dict)
│   ├── process_cifar.py           # tiền xử lý CIFAR-10-C/100-C từ file .npy Zenodo
│   ├── learner/                   # dnn.py (lớp cơ sở + chọn mẫu C1/C4), tent.py, sar.py, eata.py, bitta.py, simatta.py
│   ├── models/ResNet.py           # ResNet-18 (kiểu CIFAR) và ResNetDropout18 (torchvision + Dropout cho MC-Dropout)
│   ├── data_loader/               # CIFAR10/100, TinyImageNet, PACS, ImageNet-R, ColoredMNIST, WaterBirds
│   ├── methods/memo/              # MEMO (runner riêng tự chứa, chỉ Fully TTA)
│   └── utils/                     # loss_functions, memory (FIFO), active_memory (ActivePriorityFIFO), atta_dataloader...
├── scripts/
│   ├── smoke_test.sh              # kiểm tra nhanh 3 setting (--nsample 500) trước khi chạy full
│   ├── run_bitta_family.sh        # 1 run: <method> <dataset> <setting> <seed>  (TENT/EATA/SAR/BiTTA/BiTTA-Proposal/SimATTA)
│   ├── run_memo_family.sh         # MEMO (Fully): <method> <dataset> <corruption> <seed> [level]
│   ├── run_all_bitta_family.sh    # 270 run nhóm BiTTA (có lọc SETTINGS/DATASETS, SKIP_DONE)
│   └── run_all_other_methods.sh   # MEMO (lọc WHICH/SETTINGS/DATASETS)
├── tests/                          # test nhẹ, CPU-only (xem "Chạy test nhẹ" trong mục Cài đặt)
├── dataset/                       # CIFAR-10-C đã chuẩn bị sẵn; các bộ khác tải theo README con
├── domainbed_dataset/             # PACS (tải theo domainbed_dataset/PACS/README.md)
├── pretrained_weights/            # checkpoint nguồn theo từng dataset (đã có sẵn)
├── log/                           # output (online_eval.json)
├── results/aggregate_results.py   # tổng hợp bảng so sánh theo (dataset, setting)
├── LICENSE                        # MIT, cho phần code riêng của project
├── requirements.txt
├── requirements-dev.txt           # thêm pytest, dùng khi chạy tests/
└── pytest.ini
```

## Cài đặt

```bash
pip install -r requirements.txt
```

Yêu cầu Python ≥ 3.9, PyTorch ≥ 2.0. Khuyến nghị dùng GPU (CUDA) cho các lần chạy benchmark đầy đủ; tuy nhiên
`src/main.py`, các learner (`DNN`, `BiTTA`, `EATA`, ...) và `src/methods/memo/` đều hỗ trợ chạy trên CPU qua `device`
để chạy test và smoke-test local.

Phiên bản trong `requirements.txt` là **cận dưới tối thiểu**, không pin cứng — các lần chạy thật của đề án (293 lượt)
thực hiện trên Kaggle, không phải trên máy phát triển local, nên không chốt chính xác một bộ phiên bản duy nhất.

### Chạy test nhẹ (không cần GPU)

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/` gồm 54 bài test CPU-only (kiểm tra logic bộ nhớ FIFO/ActivePriorityFIFO, hiệu chuẩn Platt online, entropy nhị phân,
kiến trúc ResNet, nạp checkpoint trên CPU/GPU, import module lõi và e2e giả lập cho các learner chính) — **không** thay thế
`scripts/smoke_test.sh`, vốn chạy thử toàn bộ pipeline trên dữ liệu thật.

## Chuẩn bị dữ liệu và checkpoint

Mỗi thư mục con của `dataset/`, `domainbed_dataset/`, `pretrained_weights/` có `README.md` riêng (nguồn tải, cấu trúc
thư mục, cách tạo checkpoint). Tóm tắt:

| Dataset | Dữ liệu | Checkpoint |
|---|---|---|
| CIFAR-10-C / CIFAR-100-C | `dataset/CIFAR-10-C`, `dataset/CIFAR-100-C` | `pretrained_weights/cifar10\|cifar100/cp_last_<seed>.pth.tar` |
| Tiny-ImageNet-C | `dataset/Tiny-ImageNet-C` | `pretrained_weights/tiny-imagenet/cp_last_<seed>.pth.tar` |
| PACS | `domainbed_dataset/PACS` | `pretrained_weights/pacs/cp_last.pth.tar` (1 file chung) |
| ImageNet-R | `dataset/imagenet-r` | **không cần** (torchvision pretrained) |
| ColoredMNIST | `dataset/ColoredMNIST` (tự tạo từ MNIST) | `pretrained_weights/colored-mnist/cp_last_<seed>.pth.tar` (tự huấn luyện) |
| WaterBirds | `dataset/WaterBirds/waterbird_complete95_forest2water2/` (`metadata.csv` + ảnh, hoặc file `*.h5py`) | `pretrained_weights/waterbirds/cp_last.pth.tar` (1 file chung, tự huấn luyện `--method Src --src train`) |

Checkpoint được tạo bằng `src/main.py --method Src` — xem `pretrained_weights/README.md`.
**Cả 7 phương pháp dùng chung dữ liệu và checkpoint này** (SimATTA qua cùng `data_loader/` với nhóm BiTTA, MEMO qua
`utils/data.py`), nên không cần chuẩn bị riêng cho MEMO.

## Cách chạy

### 1. Kiểm tra nhanh (bắt buộc trước khi chạy full)

```bash
bash scripts/smoke_test.sh
```

### 2. Một run

```bash
# bash scripts/run_bitta_family.sh <method> <dataset> <setting> <seed>
bash scripts/run_bitta_family.sh bitta_proposal cifar10_c continuous 0
bash scripts/run_bitta_family.sh tent           pacs       mixed      0
bash scripts/run_bitta_family.sh eata           imagenet_r fully      1
bash scripts/run_bitta_family.sh simatta        waterbirds fully      0
```

`method`: `tent | eata | sar | bitta_baseline | bitta_proposal | simatta` · `dataset`: `cifar10_c | cifar100_c |
tiny_imagenet_c | pacs | imagenet_r | colored_mnist | waterbirds` · `setting`: `continuous | mixed | fully`. Script từ
chối tổ hợp không thuộc kịch bản. Biến môi trường: `NSAMPLE` (giới hạn số ảnh; ImageNet-R mặc định 10000), `FISHER_SIZE`
(EATA, mặc định 2000).

MEMO có script riêng (episodic, không đi qua `src/main.py`):

```bash
# MEMO (chỉ Fully, từng corruption): bash scripts/run_memo_family.sh memo <dataset> <corruption> <seed> [level]
NSAMPLE=2000 bash scripts/run_memo_family.sh memo cifar10 gaussian_noise 0 5
bash scripts/run_memo_family.sh memo waterbirds test 0
```

### 3. Toàn bộ kịch bản

```bash
bash scripts/run_all_bitta_family.sh          # 270 run nhóm BiTTA (gồm SimATTA)
bash scripts/run_all_other_methods.sh         # 23 run MEMO
# hoặc từng phần, có thể chạy tiếp sau khi bị ngắt:
SETTINGS=continuous DATASETS=cifar10_c SKIP_DONE=1 bash scripts/run_all_bitta_family.sh
DATASETS=waterbirds NSAMPLE=2000 bash scripts/run_all_other_methods.sh
```

### 4. Tổng hợp bảng so sánh

```bash
cd results
python aggregate_results.py --dataset cifar10_c --setting continuous
python aggregate_results.py --all
```

Mixed shift báo cáo accuracy tích luỹ tại 25/50/75/100% luồng dữ liệu (như Table 2 của paper BiTTA).

## Ba setting được cài đặt như thế nào

| Setting | Cách chạy trong `src/main.py` | Áp dụng |
|---|---|---|
| Continuous | `--tgt cont` — 1 tiến trình, 15 corruption (hoặc 3 domain PACS: art → cartoon → sketch) nối tiếp, **không reset** mô hình | 4 dataset có corruption/domain |
| Mixed shift | `--tgt cont --random_setting` — các corruption/domain **trộn ngẫu nhiên** trong 1 luồng | chỉ CIFAR-10-C, PACS (`data_loader` chỉ hỗ trợ danh sách nhiều domain cho 2 dataset này) |
| Fully TTA | `--tgt <unit>` — **mỗi corruption/domain là 1 tiến trình riêng**, khởi động từ mô hình nguồn | cả 7 dataset; ImageNet-R (`corrupt`), ColoredMNIST và WaterBirds (`test`) chỉ có 1 domain đích nên **chỉ** chạy setting này |

`src/main.py` từ chối các tổ hợp không hợp lệ (ImageNet-R/ColoredMNIST/WaterBirds với `--tgt cont`; `--random_setting` ngoài
CIFAR-10-C/PACS). Fully TTA dùng tiến trình riêng thay vì `--reset_every_corruption` vì cờ đó chỉ reset mô hình,
optimizer và bộ đệm Platt — không reset trạng thái nội bộ của EATA (`current_model_probs`) và SAR.

**MEMO** chỉ Fully (`run_memo_family.sh`, mỗi ảnh nạp lại checkpoint).

## Ghi chú kỹ thuật

### TENT\*, EATA\*, SAR\* (có binary feedback)

Chạy với `--enable_bitta`: ngoài loss gốc, mỗi batch lấy `n_active_sample` (=3) mẫu để hỏi oracle (chọn ngẫu nhiên,
`--sample_selection random` mặc định), rồi cộng thêm loss `CE` cho mẫu đúng và `complement-CE` cho mẫu sai
(`DNN.get_bitta_ssl_loss`) — cách paper BiTTA điều chỉnh các baseline. BiTTA và BiTTA-Proposal dùng
`ActivePriorityFIFO` + MC-Dropout; TENT/EATA/SAR **bắt buộc** `--memory_type FIFO` (các learner
`assert isinstance(self.mem, FIFO)`). Siêu tham số từng method theo `tta.sh` của repo BiTTA gốc.
Không có kết quả "không feedback" của TENT/EATA/SAR trong kịch bản này.

### SimATTA (phản hồi nhị phân tích hợp sẵn)

Khác với TENT\*/EATA\*/SAR\* (binary feedback bật qua cờ `--enable_bitta`, cộng thêm vào loss entropy gốc), SimATTA tích
hợp phản hồi nhị phân ngay trong cơ chế chọn mẫu: mỗi batch chọn mẫu "target" (entropy cao, nguy cơ sai) để hỏi oracle
1 bit đúng/sai (`--feedback_error_rate` mô phỏng nhiễu phản hồi) và mẫu "source-like" (entropy thấp) được chính mô hình
đóng băng trước thích nghi gán pseudo-label để chống catastrophic forgetting — xem `learner/simatta.py`. Port từ
`BiTTA/learner/simatta_bin.py`, bản phản hồi nhị phân của SimATTA gốc (Gui et al., "Active Test-Time Adaptation:
Theoretical Analyses and An Algorithm", ICLR 2024) mà chính tác giả BiTTA dùng làm baseline so sánh. `eh`/`el`/`steps`/
`train_bs` đã tune theo paper gốc cho PACS, Tiny-ImageNet-C, ImageNet-R; CIFAR-10-C/100-C, ColoredMNIST, WaterBirds dùng
mặc định qua CLI (`--atta_upper_th`/`--atta_lower_th`/`--atta_batch_size`) — **chưa tinh chỉnh**.

### Siêu tham số chưa có trong paper (chưa tinh chỉnh)

| Dataset | BiTTA / BiTTA-Proposal | EATA |
|---|---|---|
| ImageNet-R | mượn Tiny-ImageNet-C (`epoch 5, lr 5e-5, dropout 0.1, n_dropouts 2, restoration 0.01`) | `e_margin = 0.4·ln(200)`, `lr 2.5e-4`, `d_margin 0.05`, `fisher_alpha 2000` |
| ColoredMNIST | mượn CIFAR (`epoch 3, lr 1e-4, dropout 0.3, n_dropouts 4`) | `e_margin = 0.4·ln(2)`, `lr 5e-3`, `d_margin 0.4`, `fisher_alpha 1` |

Paper BiTTA chỉ báo cáo 1 con số/dataset cho ImageNet-R và ColoredMNIST (Table 7, Appendix C) và không nêu cấu hình chi
tiết. Coi kết quả là **xu hướng**, không phải tái lập số tuyệt đối.

### ImageNet-R và ColoredMNIST

- ImageNet-R: `--nsample` giới hạn số ảnh nạp vào RAM (lấy ngẫu nhiên theo `--seed`, giữ thứ tự gốc): `main.py` giữ toàn bộ
  tensor float32 3×224×224 (~0,6 MB/ảnh), 30.000 ảnh ≈ 18 GB (đỉnh gấp đôi khi `torch.stack`).
- ColoredMNIST: loader tự tạo `train1.pt`/`train2.pt`/`test.pt` từ MNIST ở lần chạy đầu (cần internet) và đọc
  `.pt` bằng `torch.load(..., weights_only=False)` (bắt buộc với PyTorch ≥ 2.6). Nguồn `all_train` chỉ được nạp khi huấn
  luyện checkpoint (`--method Src`).

### MEMO và WaterBirds

- **MEMO**: 32 augmix/ảnh + 1 bước SGD rồi nạp lại checkpoint → rất chậm. Tăng tốc mà giữ đúng thuật toán: `PROFILE=<n>`
  đo thời gian (augmix CPU / forward-backward GPU), `SHARDS=<k>` chia ảnh thành k phần chạy song song trên 1 GPU rồi gộp
  (mỗi ảnh độc lập nên kết quả tương đương); `NSAMPLE` chỉ dùng khi bắt buộc (đổi giao thức, phải ghi rõ). CIFAR dùng
  ResNet-18 kiểu CIFAR (conv1 3×3), đúng kiến trúc checkpoint.
- **WaterBirds** (Fully TTA, 7 phương pháp): chỉ số chính = trung bình 4 nhóm (`avg_group`) và nhóm tệ nhất (`worst_group`);
  nhóm BiTTA ghi `waterbirds_groups.json` cạnh `online_eval.json`. Cấu hình BiTTA/EATA mượn Tiny-ImageNet-C (chưa tinh chỉnh).

### Cache

`target_train_set` được cache ở `./cached_data/` với khoá **không chứa `--nsample`**. Sau khi đổi `--nsample` (ví dụ
smoke test rồi chạy full) hãy xoá `cached_data/<dataset>_*`. Với `--tgt cont`, cache của từng corruption được xoá ngay
sau khi chạy xong để tránh đầy ổ.

### Định dạng log

`log/<dataset>/<TENT|EATA|SAR|BiTTA|SimATTA>/tgt_<...>/<log_prefix>/.../online_eval.json`, với `log_prefix =
<method>_<dataset>_<setting>_s<seed>`; Continuous/Mixed nằm dưới `tgt_cont/` (Mixed: thư mục con `random/`), Fully nằm dưới
`tgt_<unit>/`. Thư mục `<dataset>` là giá trị `--dataset` của `main.py`: `cifar10`, `cifar100`, `tiny-imagenet`, `pacs`,
`imagenetR`, `colored-mnist`, `waterbirds`.

MEMO ghi log văn bản (dòng `Result under <unit>. ... average: X`): `log/memo_<method>_<dataset>_s<seed>/<dataset>_<unit>_L<level>_s<seed>.txt`;
`results/aggregate_results.py` đọc định dạng này.

## Mở rộng project

### Thêm dataset mới

1. Thêm entry `opt` vào `src/conf.py` (theo mẫu `CIFAR10Opt`/`PACSOpt`).
2. Viết class Dataset trong `src/data_loader/` trả về bộ ba `(ảnh, nhãn, nhãn_domain)`; đăng ký nhánh trong
   `data_loader.domain_data_loader`.
3. Đăng ký nhánh `elif '<tên>' in conf.args.dataset:` trong `src/main.py` (chọn `opt`).
4. Thêm nhánh cho EATA (tính Fisher) trong `learner/eata.py` và lớp chuẩn hoá trong `utils/normalize_layer.py`.
5. Thêm ca tương ứng trong `scripts/run_bitta_family.sh` và `results/aggregate_results.py`.

### Model

Chỉ dùng ResNet-18: `resnet18` (`ResNet.ResNet18`, kiểu CIFAR, train từ đầu) và `resnet18_pretrained` (`ResNetDropout18` —
torchvision ResNet-18 + Dropout sau mỗi residual block cho MC-Dropout).

## License / nguồn gốc code

`src/*` (trừ `methods/`) là repo BiTTA gốc của đề án đã được rút gọn theo kịch bản (TENT/EATA/SAR/BiTTA/SimATTA, 7 dataset,
ResNet-18), cộng phần chọn mẫu C1 + C4 của Proposal trong `learner/dnn.py`; không chỉnh sửa logic thuật toán của các
phương pháp (`learner/simatta.py` port từ `BiTTA/learner/simatta_bin.py` của cùng repo gốc, không phải code tự viết).
`src/methods/memo/` là bản cài đặt MEMO tự chứa theo paper.

Giấy phép cho phần code của riêng project này: xem [`LICENSE`](LICENSE) (MIT, khớp với giấy phép của BiTTA gốc).


## Trạng thái kiểm chứng

- **Unit & Mock-E2E tests (`pytest`, 54/54 passed trên CPU):** kiểm tra toàn diện bộ nhớ FIFO / `ActivePriorityFIFO`, công thức Platt calibration và entropy nhị phân của BiTTA-Proposal, kiến trúc ResNet-18, nạp checkpoint từ `pretrained_weights/` trên CPU, và vòng chạy giả lập end-to-end cho các phương pháp (`TENT*`, `EATA*`, `SAR*`, `BiTTA`, `BiTTA-Proposal`, `SimATTA`, `MEMO`).
- **E2E trên dữ liệu thật `CIFAR-10-C` (CLI thật trên Windows CPU với checkpoint `pretrained_weights/cifar10/cp_last_0.pth.tar`):**
  - **Fully TTA (cả 7 phương pháp, `gaussian_noise-5`, seed 0):** `BiTTA-Proposal`, `BiTTA` gốc, `TENT*`, `EATA*`, `SAR*`, `SimATTA` (mỗi lần 1 batch 64 ảnh qua `src/main.py`) và `MEMO` (5 ảnh qua `src/methods/memo/main.py --data_root dataset`) đều chạy thông suốt, thoát mã 0 và ghi `online_eval.json` / log text hợp lệ.
  - **Continuous & Mixed shift (`BiTTA-Proposal`):** `--tgt cont --nsample 65` chạy thông suốt cả 15 loại nhiễu liên tiếp và kích hoạt hiệu chuẩn Platt (`platt_fitted = 1` từ 21 cặp phản hồi trở lên); `--tgt cont --random_setting --nsample 513` (8 batch trộn ngẫu nhiên) ghi `random/online_eval.json` hợp lệ.
  - **Khảo sát tiền đề (`verify/premise_check.py --dataset cifar10_c --nsample 256`):** kiểm tra ảnh sạch đạt 0.960 / 0.930 / 0.935 qua 3 seed và xuất đầy đủ `.csv` / `.png`.
- **Thực nghiệm đầy đủ (293 lượt chạy):** thực hiện trên Kaggle GPU theo ma trận kịch bản ở trên; kết quả gốc lưu trong `log/`.
