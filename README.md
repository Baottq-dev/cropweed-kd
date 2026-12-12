# cropweed-kd

Knowledge distillation cho phân tích cây trồng – cỏ dại từ ảnh UAV, thí nghiệm chính trên PhenoBench và tổng quát hóa sang GrowliFlower, WeedsGalore, SB20, WeedMap.

## Cấu trúc

- `src/cropweed_kd/`: package. Mọi logic nằm ở đây, có test, và được dùng qua lệnh `cropweed-kd`.
- `tests/`: test chạy trên CPU.
- `data/manifests/`: manifest sha256 của PhenoBench và các tập con đã chốt.
- `third_party/Mask2Former`: submodule, code gốc của tác giả, ghim ở commit `9b0651c`. Đây cũng là commit dùng để build wheel MSDeformAttn.

## Cài đặt

```bash
conda create -n cropweed-kd python=3.12
conda activate cropweed-kd
pip install -e ".[dev,eval]"
pytest
```

Clone kèm submodule bằng `git clone --recurse-submodules`, hoặc chạy `git submodule update --init` sau khi clone. Lệnh `mask2former` cũng tự lấy submodule nếu chưa có. Extra `d2` cài các gói mà detectron2 và Mask2Former cần khi chạy. Bản thân detectron2 cài từ wheel dựng sẵn (mục bên dưới).

## Lệnh

`cropweed-kd --help` liệt kê các lệnh; `cropweed-kd <lệnh> --help` cho tùy chọn của từng lệnh. `python -m cropweed_kd` tương đương.

| Lệnh | Việc |
|---|---|
| `convert-phenobench` | Chuyển bản xuất FiftyOne của PhenoBench sang layout chính thức, ghi hoặc kiểm manifest |
| `make-splits` | Tạo hoặc kiểm các tập con PhenoBench đã chốt |
| `fetch-phenobench` | Tải PhenoBench ở revision đã ghim, chuyển đổi, so với manifest |
| `smoke` | Kiểm tra GPU: bf16, TF32, `torch.compile`, SDPA |
| `evaluate` | Chấm một thư mục dự đoán theo đúng cách của `phenobench-eval` |
| `wheels` | Build, lưu, cài và kiểm tra extension biên dịch (detectron2, MSDeformAttn) |
| `mask2former` | Train hoặc chạy thử (probe) Mask2Former trên PhenoBench bằng trainer gốc của tác giả |
| `task` | Chạy trọn một việc có tên (chuỗi lệnh ở trên), ghi một báo cáo gộp và đẩy lên HF |

## Dữ liệu PhenoBench

Nguồn là bản công khai `Voxel51/PhenoBench_Raw` trên Hugging Face, ghim revision `a0d588138e85880fff26054c0180f537d7c8f947`. Converter dựng lại đúng layout chính thức của PhenoBench để `phenobench-eval` chạy trực tiếp:

```bash
cropweed-kd convert-phenobench --src data/PhenoBench_Raw --dst data/processed/phenobench \
    --manifest data/manifests/phenobench.csv
```

Lần chạy sau dùng `--verify data/manifests/phenobench.csv` để kiểm tra từng file khớp manifest. Manifest băm nội dung pixel, không băm byte của file PNG, nên kết quả giống nhau giữa các máy dù phiên bản zlib khác nhau.

Các tập con (train, val nội bộ, val chính thức, test) đã chốt trong `data/manifests/phenobench_splits.csv`, luật chọn mô tả ở docstring của `src/cropweed_kd/data/splits.py`. Kiểm lại:

```bash
cropweed-kd make-splits --manifest data/manifests/phenobench.csv --out data/manifests/phenobench_splits.csv --check
```

## Đánh giá

`cropweed-kd evaluate` chấm một thư mục dự đoán có cùng layout mà `phenobench-eval` đọc (`semantics/`, `plant_instances/`, `leaf_instances/`):

```bash
cropweed-kd evaluate --gt data/processed/phenobench --split val --pred <thư mục dự đoán> \
    --leaves --official --report report.json --per-image per_image.csv
```

- **Cách tính giống hệt bộ chấm chính thức:**
  - IoU của đất, cây trồng, cỏ tính trên toàn tập; cây bị cắt (lớp 3, 4) gộp vào cây trồng và cỏ.
  - PQ tính theo từng ảnh rồi lấy trung bình trên các ảnh có lớp đó.
  - Bỏ các cây hiện dưới 50% trong tile, và bỏ dự đoán nằm quá nửa trong những cây đó.
  - PQ+ = (IoU đất + PQ cây trồng + PQ cỏ) / 3.
- **Kết quả khớp tuyệt đối, không chỉ xấp xỉ:**
  - Các phép tính float32 làm đúng thứ tự như bộ chấm, nên mọi số đều trùng khít.
  - `tests/test_metrics_vs_official.py` kiểm điều này trên dữ liệu tổng hợp và trên ảnh val thật.
- **Nhanh hơn khoảng 20 lần:** khoảng 130 ms mỗi ảnh trên CPU laptop, so với khoảng 2,7 giây của bộ chấm chính thức. Vì vậy bản này dùng để chấm val trong lúc train.
- **Số trong paper** lấy từ bộ chấm chính thức. `--official` chạy thêm bộ chấm đó và báo hai bên có khớp sau khi làm tròn hay không.
- **`--per-image`** ghi số liệu của từng ảnh, dùng cho thống kê bootstrap.

## Extension biên dịch: detectron2 và MSDeformAttn

Hai extension này phải biên dịch đúng với bản torch đang dùng. Build một lần cho mỗi bộ (torch, CUDA, kiến trúc GPU), lưu wheel lại, các lần sau chỉ cài và kiểm tra. Cần Linux, GPU CUDA và g++ ≤ 15:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[eval,build,cuda13]"   # cuda13: CUDA toolkit 13.0.2 từ PyPI; bỏ nếu dùng toolkit có sẵn
cropweed-kd wheels build --out wheels/
```

- **Mã nguồn ghim:** detectron2 `120de07`, Mask2Former `9b0651c`. OneFormer (`4962ef6`) và MaskDINO (`3831d85`) có phần biên dịch của op MSDeformAttn giống hệt Mask2Former, nên dùng chung một wheel. Lệnh build tự kiểm điều này.
- **Build đúng mã gốc.** Ngoại lệ duy nhất đã được quyết từ trước: nếu file CUDA của MSDeformAttn chỉ lỗi biên dịch ở hai dòng `AT_DISPATCH_FLOATING_TYPES(value.type(), ...)`, hai dòng đó được đổi thành `value.scalar_type()` rồi build lại. Mọi lỗi khác làm dừng build. Bản vá nếu có được ghi trong `build_info.json`.
- **Kiểm tra sau build:**
  - MSDeformAttn CUDA so với `ms_deform_attn_core_pytorch` của repo gốc, cả kết quả lẫn gradient, sai số dưới 1e-4 ở fp32;
  - các op rotated mà detectron2 tự biên dịch (box IoU, NMS, ROIAlign) cho kết quả trên GPU giống trên CPU;
  - chạy `ops/test.py` gốc của Mask2Former. Trên GPU Blackwell (sm_120), phép kiểm gradient ở D=2048 lỗi `too many resources requested for launch`: kernel backward dùng cho số kênh mỗi head là bội của 1024 (trên 1024) không chạy được với 1024 thread mỗi block. Mask2Former, OneFormer và MaskDINO dùng 32 kênh mỗi head nên không đi qua nhánh này. Lỗi này được chấp nhận và ghi vào `build_info.json`, mã gốc giữ nguyên. Mọi phép kiểm khác của `test.py` vẫn phải đạt. Riêng D=3096: `test.py` dừng ở D=2048 nên phép này được chạy riêng bằng chính hàm của `test.py`. Trên GPU 95 GiB nó hết bộ nhớ: gradcheck dựng các ma trận Jacobian dày ở float64, mỗi ma trận 17,14 GiB, tổng cộng khoảng 103 GiB. Vì vậy nó được ghi là "không chạy được", không phải "đạt". Với D=3096, op dùng đúng các kernel đã qua kiểm ở D=1025.

  Kết quả ghi trong `wheels/build_info.json`, kèm sha256 từng wheel.
- **Lưu và cài lại:**

  ```bash
  cropweed-kd wheels push wheels/ --repo <hf-user>/cropweed-kd-data
  cropweed-kd wheels pull --repo <hf-user>/cropweed-kd-data --out wheels/
  cropweed-kd wheels install wheels/      # kiểm sha256, cài, chạy lại phép kiểm tra
  ```

## Mask2Former

`cropweed-kd mask2former` chạy Mask2Former R50 trên PhenoBench bằng chính `train_net.Trainer` của tác giả, nạp từ submodule.

- **Công thức:** `configs/coco/panoptic-segmentation/maskformer2_R50_bs16_50ep.yaml`, khởi tạo từ trọng số ImageNet R-50 mà config đó dùng.
  - Model, mapper large-scale jitter, AdamW (hệ số 0,1 cho backbone), gradient clipping, AMP fp16, loss và ngưỡng suy luận đều giữ nguyên như gốc.
- **Adapter chỉ đặt những thứ sau:**
  - Dataset: đất là stuff, cây trồng và cỏ là thing. Cây bị cắt ở mép tile (lớp 3, 4) được train như cây trồng và cỏ.
  - Độ dài lịch lấy từ baseline Mask2Former chính thức của PhenoBench: 400.000 lượt ảnh (50.000 vòng ở batch 8), tức 25.000 vòng ở batch 16, khoảng 284 epoch. Hai mốc giảm LR giữ đúng tỉ lệ của công thức.
  - Không tuning siêu tham số: mọi model chạy công thức gốc như nhau.
  - Thêm lật dọc ngay sau lật ngang của công thức.
  - Chấm val mỗi 10% lịch, giữ checkpoint tốt nhất theo PQ+ và checkpoint cuối, không ghi checkpoint nào khác.
  - Tắt `ASPECT_RATIO_GROUPING`. Mọi tile đều 1024×1024 nên việc gom nhóm chỉ đổi thứ tự ảnh. Tắt nó đi thì batch không phụ thuộc số worker.
  - Ảnh test giữ nguyên 1024 px.
- **Tái lập:** thứ tự ảnh và augmentation chỉ phụ thuộc (seed, epoch, chỉ số ảnh), không phụ thuộc số worker.
- **Đánh giá:** chạy fp32 thật (không autocast, không TF32). Checkpoint tốt nhất được chấm lại, xuất PNG, rồi so với bộ chấm chính thức.

```bash
cropweed-kd mask2former probe --data <work>/data/phenobench --out <thư mục>   # bộ nhớ, tốc độ, kiểm tra
cropweed-kd mask2former train --data <work>/data/phenobench --out <thư mục> --seed 0
```

- **`probe`** chạy 60 vòng ở batch của công thức và báo:
  - bộ nhớ GPU, giây mỗi vòng, thời gian chờ dữ liệu;
  - data loader có cho cùng các batch đầu với 0 và 3 worker hay không;
  - kết quả đánh giá fp32 trên 40 ảnh val có khớp bộ chấm chính thức không;
  - thời gian dự kiến cho lịch đầy đủ.
- **`train`** ghi các file sau vào thư mục chạy:
  - `summary.json`: cấu hình, sha256 của nhãn và của trọng số khởi đầu, augmentation đã dùng, precision, từng lần chấm, checkpoint tốt nhất, so sánh với bộ chấm chính thức;
  - `per_image.parquet`, `metrics.json`, `log.txt`, `config.yaml`;
  - `predictions_val.zip`: dự đoán của checkpoint tốt nhất trên val, để phân tích sau mà không phải chạy lại model;
  - `submission_test.zip`: dự đoán của checkpoint tốt nhất trên tập test ẩn, đúng định dạng nộp Codabench (thư mục `semantics/` và `plant_instances/`), đã qua `phenobench.tools.validator` chính thức;
  - `model_best_fp32.pth` và `weights.json`: trọng số fp32 của checkpoint tốt nhất (định dạng detectron2) cùng sha256. Mọi tensor số thực đều được kiểm là fp32;
  - hai checkpoint đầy đủ (chỉ trên đĩa cục bộ).
- **Thứ tự sau khi train:** lưu trọng số trước, rồi chấm val, rồi dự đoán test. Mỗi phần chạy độc lập: một phần lỗi thì lỗi được ghi vào `summary.json`, các phần khác vẫn chạy. Lượt chỉ tính là đạt khi cả ba phần đều qua.
- **Quỹ thời gian:** lượt tự dừng nếu dự báo vượt `--budget-hours` (mặc định 10,5).

Test của adapter (`pytest -m detectron2`) chạy được trên laptop không có GPU. Cách làm: trỏ `CROPWEED_KD_DETECTRON2_SRC` tới một bản checkout detectron2 ở commit đã ghim, rồi cài extra `d2`.

## Chạy theo việc: `cropweed-kd task`

Một việc là một chuỗi lệnh cố định, kèm các gói phụ nó cần. Danh sách đầy đủ xem bằng `cropweed-kd task --help`.

| Việc | Làm gì |
|---|---|
| `smoke` | Kiểm tra GPU; tải PhenoBench và so với manifest |
| `build_wheels` | Build detectron2 và MSDeformAttn, kiểm tra, đẩy lên `<hf-user>/cropweed-kd-data` |
| `check_wheels` | Tải wheel từ `<hf-user>/cropweed-kd-data`, kiểm sha256, cài, kiểm tra |
| `mask2former_probe` | Cài wheel, tải PhenoBench, chạy `mask2former probe`. Checkpoint ở lại đĩa của máy, chỉ đẩy log và báo cáo |
| `mask2former_r50_seed0`, `_seed1`, `_seed2` | Mask2Former R50 ở 1 mm/px, công thức gốc với lịch của PhenoBench, mỗi việc một seed. Mỗi seed khoảng 8 giờ, vừa một session. Đẩy kết quả, log, `predictions_val.zip` và `submission_test.zip` lên `cropweed-kd-results`; trọng số fp32 lên `cropweed-kd-ckpt` |

```bash
cropweed-kd task build_wheels --work /data/work --hf-user <hf-user> --install-extras
```

Mỗi lần chạy tạo một thư mục `<work>/runs/<việc>/<giờ UTC>/`, gồm:

- báo cáo JSON của từng lệnh;
- `task.log`, chứa toàn bộ output;
- `report.json`, gộp tất cả, kèm commit, phiên bản gói và thời gian.

Thư mục này được đẩy lên dataset `<hf-user>/cropweed-kd-results`, tại `<việc>/<giờ UTC>/`, kể cả khi việc lỗi. Không có tài khoản HF thì việc vẫn chạy, chỉ không đẩy gì. `--install-extras` cài các gói phụ của việc vào môi trường đang chạy, và chỉ dùng được khi đã cài bằng `pip install -e`.

Việc có train model còn đẩy trọng số lên dataset `<hf-user>/cropweed-kd-ckpt`, cùng đường dẫn `<việc>/<giờ UTC>/`, kể cả khi một bước sau train lỗi. Đẩy trọng số không được thì việc bị tính là lỗi, và báo cáo ghi thư mục cần tải về trước khi session tắt. Trước khi chạy, lệnh đọc quyền của token HF. Token không được ghi vào `cropweed-kd-results` hoặc `cropweed-kd-ckpt` thì lệnh dừng ngay, không chạy lượt dài vô ích.

## Trên molab

Notebook molab không nằm trong repo. Nó là lớp mỏng, không chứa logic riêng: chỉ cài package rồi gọi `cropweed-kd task`, nên chỉ cần tải lên molab một lần. Ô cấu hình có `HF_USER` và `TASK`; thường chỉ phải đổi `TASK`.

1. Mở notebook trên molab, bật GPU, thêm `HF_TOKEN` vào Secrets.
2. Đặt `TASK`, ví dụ `build_wheels`.
3. Chạy ô "Bước 1" (hoặc Run all). Các ô chạy lần lượt từ trên xuống:
   - Bước 0: xem máy.
   - Bước 1: lấy code mới nhất từ GitHub, tạo venv, cài torch và package.
   - Bước 2: chạy `cropweed-kd task <TASK>`, hiện đuôi log trong lúc chạy.
   - Bước 3: hiện báo cáo và nơi đã đẩy lên HF.

Muốn thêm hay sửa việc thì sửa `src/cropweed_kd/runtime/tasks.py` rồi push. Notebook giữ nguyên.
