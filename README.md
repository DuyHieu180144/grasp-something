# grasp-something

Cầm–nắm và nhặt–đặt vật bằng tay robot trong MuJoCo.

## Repo có gì

| Thư mục | Nội dung |
|---|---|
| `grasp_bank/` | Ngân hàng cách cầm cho tay Inspire thả nổi: thêm vật → dựng bank → xem lại (CPU) |
| `robot_sim/` | H1-2 + tay Inspire, cuRobo lập kế hoạch tay máy, nhặt–đặt tương tác (cần GPU) |
| `box_sort/` | Robot STAR1 lật hộp (flick / flip) trên bàn |
| `grasp_opt/` | Planner cũ: tay thả nổi nhặt vật ở A, đặt ở B |
| `hands/` | Model tay Inspire (MJCF + mesh) |
| `assets/` | URDF/mesh robot (bản copy dex-urdf, H1-2, STAR1) |

Danh sách lệnh đầy đủ: [COMMANDS.md](COMMANDS.md).

## Cài đặt

Python 3.11, venv `.venv` tạo bằng `uv`. Cần GPU NVIDIA (driver CUDA ≥ 12) cho `robot_sim/`.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
git clone https://github.com/NVlabs/curobo ../curobo
(cd ../curobo && uv pip install ".[cu13-torch]")   # cuRobo + torch CUDA
uv pip install -r requirements.txt
```

Không cài lại `torch` từ PyPI (sẽ đè mất bản CUDA của cuRobo).

Kiểm tra:

```bash
python -c "import torch; print(torch.cuda.is_available())"
python robot_sim/h1_2_inspire.py --check
```

## Chạy

```bash
# Ngân hàng cách cầm
python grasp_bank/build_bank.py beer_can          # dựng bank (~9 phút)
python grasp_bank/view_bank.py beer_can           # xem bank

# Nhặt–đặt với H1-2 (kéo "bóng" đích trong viewer)
python robot_sim/pick_place.py --object beer_can

# STAR1 lật hộp
python box_sort/run_flip.py --seed 3

# Planner cũ (chạy trong grasp_opt/)
cd grasp_opt && python run_demo_grasp.py --object cup_small
```
