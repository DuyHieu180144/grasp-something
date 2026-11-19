# grasp-something

Lập kế hoạch cầm–nắm cho tay robot **Inspire** (thả nổi, có trọng lực) trong MuJoCo:
nhặt vật ở A, nhấc 5 cm, đặt xuống B = A + 20 cm (+x), kiểm tra bằng mô phỏng vật lý.

Tách ra từ repo `dex-retargeting` (thư mục cũ `mujoco_models/grasp_opt/`) ngày 2026-11-19.
**Không phụ thuộc thư viện `dex_retargeting`** khi chạy — chỉ mượn ý tưởng hàm cost kiểu
dex-retargeting (đã viết lại bằng torch trong `grasp_optimizer.py`).

## Cấu trúc

```
grasp-something/
├── grasp_opt/                 # mã nguồn planner (chạy từ trong thư mục này)
│   ├── scene.py               # cảnh MuJoCo + phép thử vật lý (approach/close/lift/carry/place)
│   ├── grasp_optimizer.py     # FK torch của tay Inspire, ObjectField (SDF), cost kiểu dex-retargeting
│   ├── demo_grasp.py          # planner chính: lưới tư thế cổ tay → prescreen → kiểm tra MuJoCo
│   ├── run_demo_grasp.py      # ĐIỂM VÀO chính (--object <tên>, --replay N, --gif, --no-view)
│   ├── measure_hand.py        # đo tay Inspire → ngưỡng nắm / nhón (WRAP_D_MIN/MAX, WRAP_L_MIN)
│   ├── run_grasp_opt.py       # pipeline tối ưu cũ (mug) + --check-fk
│   ├── add_object.py          # thêm vật từ .obj (CoACD, khối lượng, thả thử tìm tư thế đứng yên)
│   ├── make_cylinder.py, make_box.py   # sinh vật đơn giản
│   ├── grasp_default.json     # luật cầm mặc định; objects/<tên>/grasp.json để ghi đè
│   ├── human_grasp_*.json     # template cầm theo demo (mug, cup, rubik)
│   ├── objects/               # các vật đã chuẩn bị (mug GSO, cup_small, link2, rubik, test…)
│   └── results*/              # kết quả các lần chạy (không đưa lên git)
├── hands/
│   ├── hand_models.py         # loader MjSpec tay Inspire (bản rút gọn, không cần dex)
│   └── inspire/               # inspire_hand_right.xml + meshes (copy từ dex-retargeting)
└── assets/                    # bản copy của dex-urdf (URDF/mesh tay & tay máy) — nguồn vật mẫu
```

## Cài đặt

Python 3.11. Thư viện: xem `requirements.txt` (mujoco 4.0, numpy, scipy, torch CPU, pillow,
coacd — coacd chỉ cần cho `add_object.py`).

```bash
cd grasp-something
python3.11 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

Tạm thời có thể dùng luôn venv cũ: `../dex-retargeting/.venv/bin/python` (đã có đủ thư viện).

Kiểm tra nhanh:

```bash
cd grasp_opt
python run_grasp_opt.py --check-fk                    # FK torch == MuJoCo (sai số ~1e-15)
python run_demo_grasp.py --object cup_small --no-view
```

Lần đầu chạy một vật sẽ tự tạo `objects/<tên>/sdf_cache.npz` (vài giây đến ~25 s).

## Ghi chú

- `assets/` là bản copy của [dex-urdf](https://github.com/dexsuite/dex-urdf) (xem `assets/LICENSE`).
  Đường dẫn `source` trong `objects/*/info.json` được lưu **tương đối** so với `grasp_opt/`.
- Tay Inspire: chỉ có tay phải.
- Nếu đẩy lên git: `objects/` ~2 MB sau khi bỏ `sdf_cache.npz`; `assets/` ~200 MB
  (cân nhắc git LFS hoặc chỉ giữ các mesh đang dùng).
