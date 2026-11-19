# Báo cáo grasp-something

`grasp-something_report.odt`: báo cáo theo mẫu `../Report format.odt` (cùng style). GIF được nhúng trong file;
để xem chạy trong LibreOffice Writer: Tools › Options › LibreOffice › Accessibility › "Allow animated images".
Mỗi GIF có thêm một dải khung hình tĩnh bên dưới để khi in / xuất PDF vẫn đọc được.

## Dựng lại (python của dex-retargeting/.venv)

```bash
cd grasp_opt
# 1. kết quả mới cho các vật trong phần B (plans.json + GIF)
python run_demo_grasp.py --object cup_small --no-view --gif
python run_demo_grasp.py --object rubik --no-view --gif
python run_demo_grasp.py --object cup_small_tall --no-view --gif
python ../report/scripts/exp_sideways.py          # thí nghiệm "cầm ngang" (mục B2) -> scripts/data/
cd ..
# 2. hình
python report/scripts/diagrams.py                 # sơ đồ: media/d_*.png
python report/scripts/renders.py                  # ảnh MuJoCo + GIF: media/r_*  (hoặc: renders.py sweep tasks ...)
# 3. file .odt
cd report && python build_report.py
```

- `report_content.py`: toàn bộ chữ của báo cáo (sửa ở đây).
- `build_report.py`: ghép chữ + hình vào khung của mẫu; tham chiếu hình trong chữ viết `{fig:<tên file>}`.
- Số liệu trong bảng phần B lấy từ log của các lần chạy ở bước 1; chạy lại thì cập nhật bảng tương ứng.
