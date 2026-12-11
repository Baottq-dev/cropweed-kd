# cropweed-kd

Knowledge distillation cho phân tích cây trồng – cỏ dại từ ảnh UAV, thí nghiệm chính trên PhenoBench và tổng quát hóa sang GrowliFlower, WeedsGalore, SB20, WeedMap.

## Phân vai máy

- **Laptop:** viết code, chạy test trên CPU, phân tích kết quả.
- **molab:** chuyển đổi dữ liệu, train, đánh giá. Notebook nằm ở `notebooks/molab/`.

## Cài đặt trên laptop

```bash
conda create -n cropweed-kd python=3.12
conda activate cropweed-kd
pip install -e ".[dev,eval]"
pytest
```

## Dữ liệu PhenoBench

Nguồn là bản công khai `Voxel51/PhenoBench_Raw` trên Hugging Face, ghim revision `a0d588138e85880fff26054c0180f537d7c8f947`. Converter dựng lại đúng layout chính thức của PhenoBench để `phenobench-eval` chạy trực tiếp:

```bash
cropweed-kd-convert-phenobench --src data/PhenoBench_Raw --dst data/processed/phenobench \
    --manifest data/manifests/phenobench.csv
```

Lần chạy sau dùng `--verify data/manifests/phenobench.csv` để kiểm tra từng file khớp manifest. Manifest băm nội dung pixel, không băm byte của file PNG, nên kết quả giống nhau giữa laptop và molab dù phiên bản zlib khác nhau.

Các tập con (train, val nội bộ, val chính thức, test) đã chốt trong `data/manifests/phenobench_splits.csv`, luật chọn mô tả ở docstring của `src/cropweed_kd/data/splits.py`. Kiểm lại:

```bash
cropweed-kd-make-splits --manifest data/manifests/phenobench.csv --out data/manifests/phenobench_splits.csv --check
```

## Trên molab

Mở `notebooks/molab/00_smoke_test.py`, xem ô cấu hình, rồi chạy ô "Bước 1" (hoặc Run all). Các ô chạy lần lượt từ trên xuống, ô sau tự chạy khi ô trước xong:

1. Lấy code, tạo venv, cài gói.
2. Kiểm tra GPU.
3. Tải PhenoBench, chuyển đổi và so với manifest.
4. Gom báo cáo JSON để tải về laptop.

Bước 3 gọi `python -m cropweed_kd.data.fetch`; lệnh này trả mã lỗi khác 0 nếu dữ liệu không khớp manifest.
