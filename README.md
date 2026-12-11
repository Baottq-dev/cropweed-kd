# cropweed-kd

Knowledge distillation cho phân tích cây trồng – cỏ dại từ ảnh UAV, thí nghiệm chính trên PhenoBench và tổng quát hóa sang GrowliFlower, WeedsGalore, SB20, WeedMap.

## Cấu trúc

- `src/cropweed_kd/`: package. Mọi logic nằm ở đây, có test, và được dùng qua lệnh `cropweed-kd`.
- `tests/`: test chạy trên CPU.
- `data/manifests/`: manifest sha256 của PhenoBench và các tập con đã chốt.
- `notebooks/molab/cropweed_kd.py`: notebook mỏng để chạy package trên molab. Notebook không chứa logic riêng.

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
  - chạy `ops/test.py` gốc của Mask2Former.

  Kết quả ghi trong `wheels/build_info.json`, kèm sha256 từng wheel.
- **Lưu và cài lại:**

  ```bash
  cropweed-kd wheels push wheels/ --repo <hf-user>/cropweed-kd-data
  cropweed-kd wheels pull --repo <hf-user>/cropweed-kd-data --out wheels/
  cropweed-kd wheels install wheels/      # kiểm sha256, cài, chạy lại phép kiểm tra
  ```

## Trên molab

1. Mở `notebooks/molab/cropweed_kd.py` trên molab, bật GPU, thêm `HF_TOKEN` vào Secrets.
2. Đặt `TASK` ở ô cấu hình:
   - `smoke`: kiểm tra GPU; dựng PhenoBench và so với manifest;
   - `build_wheels`: build hai extension, kiểm tra, đẩy lên `<hf-user>/cropweed-kd-data`;
   - `check_wheels`: tải wheel về, kiểm sha256, cài, kiểm tra.
3. Chạy ô "Bước 1" (hoặc Run all). Các ô chạy lần lượt từ trên xuống, ô sau tự chạy khi ô trước xong.

Mỗi lần chạy, notebook lấy code mới nhất từ GitHub, nên khi code đổi thì không phải tải lại notebook. Báo cáo và log được đẩy lên `<hf-user>/cropweed-kd-results`, trong thư mục `molab/<TASK>/`.
