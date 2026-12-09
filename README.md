# CountSeg-UAV

Knowledge distillation cho phân tích cây trồng – cỏ dại từ ảnh UAV, thí nghiệm chính trên PhenoBench và tổng quát hóa sang GrowliFlower, WeedsGalore, SB20, WeedMap.

- Đề xuất nghiên cứu: [`docs/kd-proposal/`](docs/kd-proposal/de-xuat-kd-phenobench.md)
- Kế hoạch code: [`docs/code-plan/ke-hoach-code.md`](docs/code-plan/ke-hoach-code.md), thiết kế resume: [`docs/code-plan/thiet-ke-resume.md`](docs/code-plan/thiet-ke-resume.md)
- Quyết định thiết kế: [`docs/decisions/`](docs/decisions/)

## Phân vai máy

- **Laptop:** viết code, chạy test trên CPU, phân tích kết quả.
- **molab:** chuyển đổi dữ liệu, train, đánh giá. Notebook nằm ở `notebooks/molab/`.

## Cài đặt trên laptop

```bash
conda create -n countseg python=3.12
conda activate countseg
pip install -e ".[dev,eval]"
pytest
```

## Dữ liệu PhenoBench

Nguồn là bản công khai `Voxel51/PhenoBench_Raw` trên Hugging Face, ghim revision `a0d588138e85880fff26054c0180f537d7c8f947`. Converter dựng lại đúng layout chính thức của PhenoBench để `phenobench-eval` chạy trực tiếp:

```bash
countseg-convert-phenobench --src data/PhenoBench_Raw --dst data/processed/phenobench \
    --manifest data/manifests/phenobench.csv
```

Lần chạy sau dùng `--verify data/manifests/phenobench.csv` để kiểm tra từng file khớp manifest. Manifest băm nội dung pixel, không băm byte của file PNG, nên kết quả giống nhau giữa laptop và molab dù phiên bản zlib khác nhau.

Các tập con (train, val nội bộ, val chính thức, test) đã chốt trong `data/manifests/phenobench_splits.csv`, luật chọn ở [ADR-0004](docs/decisions/0004-chia-tap-phenobench.md). Kiểm lại:

```bash
countseg-make-splits --manifest data/manifests/phenobench.csv --out data/manifests/phenobench_splits.csv --check
```

## Trên molab

Mở `notebooks/molab/00_smoke_test.py` và bấm lần lượt các nút:

1. Lấy code, tạo venv, cài gói.
2. Kiểm tra GPU.
3. Tải PhenoBench, chuyển đổi và so với manifest.

Bước 3 gọi `python -m countseg.data.fetch`; lệnh này trả mã lỗi khác 0 nếu dữ liệu không khớp manifest.
