# cropweed-kd

Knowledge distillation cho phân tích cây trồng – cỏ dại từ ảnh UAV, thí nghiệm chính trên PhenoBench và tổng quát hóa sang GrowliFlower, WeedsGalore, SB20, WeedMap.

## Cấu trúc

- `src/cropweed_kd/`: package. Mọi logic nằm ở đây, có test, và được dùng qua lệnh `cropweed-kd`.
- `tests/`: test chạy trên CPU.
- `data/manifests/`: manifest sha256 của PhenoBench và các tập con đã chốt.

## Cài đặt

```bash
conda create -n cropweed-kd python=3.12
conda activate cropweed-kd
pip install -e ".[dev,eval]"
pytest
```

## Lệnh

`cropweed-kd --help` liệt kê các lệnh; `cropweed-kd <lệnh> --help` cho tùy chọn của từng lệnh. `python -m cropweed_kd` tương đương.

| Lệnh | Việc |
|---|---|
| `convert-phenobench` | Chuyển bản xuất FiftyOne của PhenoBench sang layout chính thức, ghi hoặc kiểm manifest |
| `make-splits` | Tạo hoặc kiểm các tập con PhenoBench đã chốt |
| `fetch-phenobench` | Tải PhenoBench ở revision đã ghim, chuyển đổi, so với manifest |
| `smoke` | Kiểm tra GPU: bf16, TF32, `torch.compile`, SDPA |
| `wheels` | Build, lưu, cài và kiểm tra extension biên dịch (detectron2, MSDeformAttn) |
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

## Chạy theo việc: `cropweed-kd task`

Một việc là một chuỗi lệnh cố định, kèm các gói phụ nó cần. Danh sách đầy đủ xem bằng `cropweed-kd task --help`.

| Việc | Làm gì |
|---|---|
| `smoke` | Kiểm tra GPU; tải PhenoBench và so với manifest |
| `build_wheels` | Build detectron2 và MSDeformAttn, kiểm tra, đẩy lên `<hf-user>/cropweed-kd-data` |
| `check_wheels` | Tải wheel từ `<hf-user>/cropweed-kd-data`, kiểm sha256, cài, kiểm tra |

```bash
cropweed-kd task build_wheels --work /data/work --hf-user <hf-user> --install-extras
```

Mỗi lần chạy tạo một thư mục `<work>/runs/<việc>/<giờ UTC>/`, gồm:

- báo cáo JSON của từng lệnh;
- `task.log`, chứa toàn bộ output;
- `report.json`, gộp tất cả, kèm commit, phiên bản gói và thời gian.

Thư mục này được đẩy lên dataset `<hf-user>/cropweed-kd-results`, tại `<việc>/<giờ UTC>/`, kể cả khi việc lỗi. Không có tài khoản HF thì việc vẫn chạy, chỉ không đẩy gì. `--install-extras` cài các gói phụ của việc vào môi trường đang chạy, và chỉ dùng được khi đã cài bằng `pip install -e`.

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
