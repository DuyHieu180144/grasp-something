# Các lệnh chạy (tra nhanh)

Mọi lệnh chạy từ gốc repo, trừ `grasp_opt/` (phải `cd grasp_opt` trước).

```bash
cd ~/Documents/VinRobotics/grasp-something
source .venv/bin/activate
```

Vật hiện có:
- `grasp_bank/objects/`: beer_can, coca_can, cup_small, link2, mug, rubik
- `grasp_bank/bank/` (đã có ngân hàng): beer_can, coca_can, link2, mug — **cup_small, rubik chưa có**

---

## 0. Kiểm tra cài đặt

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python robot_sim/h1_2_inspire.py --check
python robot_sim/curobo_cfg/make_config.py --check
```

---

## 1. `grasp_bank/` — ngân hàng cách cầm (tay Inspire thả nổi, CPU)

Luồng: **thêm vật → (xem phân tích) → dựng ngân hàng → xem ngân hàng**.

### Thêm vật
```bash
python grasp_bank/add_object.py path/to/thing.obj --name thing --mass 0.2     # mesh .obj
python grasp_bank/add_object.py grasp_opt/objects/mug --name mug --mass 0.35   # thư mục có model.obj (+ model_collision_*.obj)
python grasp_bank/add_object.py --name beer_can                                # vật đã có: tính lại tư thế nằm yên
```
Tuỳ chọn thêm: `--material wood`, `--rgba`, `--units auto|m|cm|mm`, `--up z|y`, `--scale`, `--density`, `--max-parts`, `--max-poses`.

### Xem phân tích vật (chưa tìm cách cầm)
```bash
python grasp_bank/review_object.py beer_can
```

### Dựng ngân hàng (~9 phút/vật) → `grasp_bank/bank/<vật>/bank.json`
```bash
python grasp_bank/build_bank.py beer_can
python grasp_bank/build_bank.py beer_can --skip1                       # dùng lại candidates.npz
python grasp_bank/build_bank.py beer_can --skip1 --skip2               # chỉ bước 3–4
python grasp_bank/build_bank.py beer_can --skip1 --skip2 --skip3       # chỉ bước 4
python grasp_bank/build_bank.py beer_can --rerank                      # chỉ sắp xếp lại sims.json + vẽ lại review
```
Tuỳ chọn: `--budget 900` (giây cho cả quá trình), `--review 12` (số ứng viên vẽ ra).

### Xem / phát lại ngân hàng
```bash
python grasp_bank/view_bank.py beer_can                                  # tóm tắt: cách cầm cho từng chuyển đổi
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1             # viewer: lần xác nhận số 0
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --run 5     # lần số 5
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --all       # cả 30 lần, nối tiếp
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --rerun     # không cửa sổ: chạy lại, so với số đã lưu
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --seeds 20  # không cửa sổ: 20 lần nhiễu MỚI
python grasp_bank/view_bank.py beer_can --plan 66 --tr 1-0 --all         # xem kết quả bước 3
```
`--tr i-j` = nhặt ở tư thế nằm i, đặt xuống ở tư thế j. `--speed` chỉnh tốc độ phát.

---

## 2. `robot_sim/` — H1-2 + tay Inspire + cuRobo (cần GPU)

### Cảnh robot
```bash
python robot_sim/h1_2_inspire.py                  # viewer, hai tay buông
python robot_sim/h1_2_inspire.py --ready          # tay phải đưa ra trước
python robot_sim/h1_2_inspire.py --check
python robot_sim/h1_2_inspire.py --render out.png
```

### Cấu hình cuRobo
```bash
python robot_sim/curobo_cfg/make_config.py           # dựng lại urdf + yml (fit quả cầu)
python robot_sim/curobo_cfg/make_config.py --check   # FK cuRobo vs MuJoCo, tự va chạm
python robot_sim/curobo_cfg/make_config.py --post    # áp lại chỉnh sửa YAML, không fit lại quả cầu
```

### Đo tầm với
```bash
python robot_sim/reachability.py beer_can --render out.png   # ~30 s
python robot_sim/reachability.py mug --table-z 0.95
```

### Nhặt–đặt tương tác (đích = "bóng" kéo được)
```bash
python robot_sim/pick_place.py                               # beer_can
python robot_sim/pick_place.py --object coca_can + mug       # nhiều vật (mỗi vật cần bank.json)
python robot_sim/pick_place.py --object beer_can --test      # không viewer: kịch bản có sẵn
python robot_sim/pick_place.py --test --frames out_dir       # + lưu ảnh mỗi kịch bản
```
Trong viewer: **double-click** chọn vật/bóng, **Ctrl + chuột phải** kéo, **Ctrl + chuột trái** xoay.
Lần đầu mở: ~30 s làm nóng cuRobo; vật mới còn tạo bản đồ tầm với (vài phút, lưu ở `robot_sim/cache/`).

---

## 3. `grasp_opt/` — planner cũ (tay thả nổi, A → B) — chạy trong `grasp_opt/`

```bash
cd grasp_opt
python run_grasp_opt.py --check-fk                       # FK torch == MuJoCo
python run_grasp_opt.py                                  # pipeline cũ (mug lên hộp)
python run_grasp_opt.py --replay 0

python run_demo_grasp.py --object cup_small              # lập kế hoạch + mở viewer
python run_demo_grasp.py --object cup_small --no-view --gif
python run_demo_grasp.py --object cup_small --replay 0   # xem plan #0
python run_demo_grasp.py --object cup_small --hold       # ép nắm cả bàn tay
python run_demo_grasp.py --object cup_small --pinch      # ép nhón đầu ngón

python add_object.py path/to/thing.obj --name thing --mass 0.15
python add_object.py --name thing --rotate y 90          # xoay lại vật đã có
python make_cylinder.py --name cup_small --diameter 0.06 --height 0.10 --mass 0.2
python make_box.py --name rubik --size 0.057 0.057 0.057 --mass 0.09
python measure_hand.py                                   # đo tay → ngưỡng nắm/nhón
```

---

## 4. `box_sort/` — STAR1 lật hộp (flick / flip)

```bash
python box_sort/star1.py                      # viewer STAR1 + bàn
python box_sort/star1.py --check
python box_sort/star1.py --render out.png

python box_sort/run_flip.py --seed 3                    # một hộp ngẫu nhiên, lật tới khi nhãn lên trên (viewer)
python box_sort/run_flip.py --seed 3 --video out.mp4    # quay video, không cửa sổ
python box_sort/run_flip.py --seed 3 --headless         # chỉ in báo cáo
python box_sort/run_flip.py --seed 3 --label bottom     # ép nhãn ban đầu: top/front/back/bottom

python box_sort/flick_test.py                                         # hộp biên + 30 ngẫu nhiên, có GIF
python box_sort/flick_test.py --random 10 --gains '{"E": 3.0}' --out box_sort/out/flick_E3
python box_sort/flick_test.py --dirs away --no-gif
python box_sort/flick_tune.py --random 20 --jobs 18                   # dò gain của flick
python box_sort/flip_bank.py --classes large --rounds 4 --jobs 8      # tìm cách lật tốt nhất mỗi cỡ hộp
python box_sort/table_study.py --heights 0.8 0.85 0.9 --boxes 60      # chọn chiều cao bàn
```
