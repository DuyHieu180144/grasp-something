# robot_sim — Unitree H1-2 + tay Inspire trong MuJoCo, cánh tay do cuRobo lập kế hoạch

## Các file

| File | Việc |
|---|---|
| `h1_2_inspire.py` | Dựng cảnh MuJoCo: H1-2 (`assets/robots/humanoids/h1_2`), toàn thân hàn đứng yên trừ 7 khớp tay phải, tay phải thay bằng tay Inspire của bộ lập cầm, mắt `eye` / `eye_cam` trên thân. `build(start, extra)`: `extra(spec)` thêm bàn, vật… vào cảnh. |
| `curobo_cfg/make_config.py` | Dựng cấu hình cuRobo: `h1_2_grasp.urdf` (khớp ngón khớp với MJCF, khâu `rh_grasp` = khung tay H của ngân hàng) và `h1_2_right_arm.yml` (790 quả cầu va chạm, khâu `attached_object` cho vật đang cầm, mọi khớp khóa trừ tay phải). `--check`: FK cuRobo so với MuJoCo và tự va chạm khi tay buông. `--post`: áp lại các chỉnh sửa lên YAML mà không phủ lại quả cầu. |
| `reachability.py` | Đo xem tay H1-2 với tới được những cách cầm nào trong ngân hàng (IK cuRobo theo lô trên GPU). |
| `pick_place.py` | Nhặt–đặt tương tác: mỗi vật có một bóng; kéo vật hoặc bóng trong viewer, robot đưa vật về đúng chỗ và tư thế của bóng. |

```bash
python robot_sim/h1_2_inspire.py                         # mở viewer
python robot_sim/curobo_cfg/make_config.py --check
python robot_sim/reachability.py beer_can --render out.png   # ~30 s
python robot_sim/reachability.py mug --table-z 0.95
python robot_sim/pick_place.py                           # nhặt–đặt tương tác (beer_can)
python robot_sim/pick_place.py --object coca_can + rubik # nhiều vật (mỗi vật cần bank/<vật>/bank.json)
python robot_sim/pick_place.py --test --frames out_dir   # không cửa sổ: các kịch bản có sẵn
```

## Nhặt–đặt tương tác (`pick_place.py`)

`--object a + b + c` chọn vật (mặc định `beer_can`). Mỗi vật cần có ngân hàng
`grasp_bank/bank/<vật>/bank.json`, nếu chưa có thì chương trình báo lệnh `build_bank.py` cần chạy.

Mỗi vật có một **bóng**: bản sao trong suốt, cùng hình, cùng khối lượng, cùng vật lý, nhưng chỉ chạm
bàn (không chạm robot, vật hay bóng khác). **Bóng nằm ở đâu, nằm thế nào (đứng / nằm, xoay hướng nào)
thì đó là đích của vật.** Lúc mở, vật xếp thành hàng, bóng nằm ngay trước mỗi vật, và robot chưa làm gì.

Cách dùng: double-click để chọn vật hoặc bóng, giữ **Ctrl + chuột phải** để kéo, **Ctrl + chuột trái**
để xoay. Khi một vật hoặc bóng của nó vừa được dời và cả hai đã nằm yên khoảng nửa giây, robot đưa vật
về bóng. Nếu vật đang nằm trong bóng của nó, double-click lần 1 chọn vật, lần 2 (cùng chỗ) chọn bóng.
Góc trên trái: dòng đỏ báo lỗi (mỗi vật một dòng, chỉ hiện khi có lỗi), dưới cùng là dòng trạng thái.

**Lúc mở chương trình (chỉ một lần):** cuRobo làm nóng GPU, mất khoảng 30 giây. Lần đầu tiên chạy với
một vật còn tạo thêm **bản đồ tầm với** của vật đó (vài phút): IK cho vật đặt ở mọi ô 2 cm trên bàn, ở
mọi tư thế và hướng.
Bản đồ được lưu ở `robot_sim/cache/`. Sau đó mỗi vật được chạy thử một lần tính thật (vài giây),
vì lần tính đầu tiên của cuRobo chậm hơn hẳn các lần sau. Những lần mở sau chỉ đọc lại; khi ngân hàng, cấu hình robot, bàn
thay đổi thì tự tạo bản mới.

**Mỗi lần kéo vật hoặc bóng tới chỗ mới** (không khởi động lại, không reset):
1. Vật và bóng phải nằm yên trên bàn ở một tư thế đã biết. Nếu không, hiện dòng đỏ.
   Vật đã trùng bóng (lệch < 2 cm, xoay < 11°) thì không làm gì.
2. Tra bản đồ tầm với cho cả vật và bóng, không tính gì. Nếu một trong hai ngoài tầm tay, hoặc ngân
   hàng không có cách cầm cho chuyển đổi "tư thế vật → tư thế bóng", thì hiện dòng đỏ và dừng ở đây.
3. Luồng cuRobo tính trong khoảng 0,6–2 giây:
   - Lọc bằng IK theo lô: những cách cầm của chuyển đổi "tư thế vật → tư thế bóng" với tới được vật,
     có đường vào thẳng, nhấc lên được, và đặt được đúng như bóng (một bản sao đối xứng bất kỳ của
     tư thế bóng, ví dụ lon đứng thì xoay quanh trục nào cũng được).
   - Với cách cầm tốt nhất qua được bước lọc, lập 7 đoạn quỹ đạo: tới điểm chờ → tiếp cận thẳng →
     nhấc thẳng lên → mang tới trên đích → hạ thẳng xuống → rút tay thẳng ra → về điểm nghỉ.
   - Mọi vật trên bàn là vật cản. Khi mang vật, vật được gắn vào tay thành các quả cầu để cuRobo tránh va chạm. Tốc độ được giới
     hạn sao cho gia tốc của vật ≤ 2 m/s², đúng mức ngân hàng đã thử.
4. MuJoCo chạy theo thời gian thực. Cánh tay bám theo quỹ đạo. Ngón tay dùng đúng luật của ngân hàng:
   khép có dừng khi chạm, rồi siết bằng mô-men đã tính. Khi hạ vật thì dừng ngay lúc vật chạm bàn.

Các tình huống đặc biệt:
- Kéo vật đi trong lúc robot đang tới hoặc đang tiếp cận: robot quay về, rồi tính lại cho chỗ mới.
- Vật tuột khỏi tay: robot quay về.
- Lúc nghỉ, tay thả lỏng và buông như tay trái. Trước khi làm việc, tay đưa ra ngoài một chút rồi mới
  mở chữ C, vì nếu mở chữ C ngay khi tay đang buông thì ngón cái chạm hông.

Bài thử `--test` (2026-11-24, beer_can, bàn 1.0 m):

| Kịch bản | Kết quả |
|---|---|
| Vật nằm giữa bàn → bóng đứng ở góc phải | tính 1,3–2,5 s, lệch 5–8 mm, 0° |
| Bóng dời chỗ khác, nằm, xoay 90° (vật đang đứng) | tính 1,0–1,1 s, lệch 7–8 mm, 3° |
| Bóng ngoài tầm với | báo lỗi đỏ ngay, không tính |
| Vật bị dời khi robot đang tiếp cận | robot quay về, tính lại (0,9 s), lệch 2 mm |

Chạy cùng `mug` trên bàn (`--object beer_can + mug`): beer_can vẫn đạt cả 4 kịch bản. mug (úp ngược →
úp ngược) báo "không mang tới đích được": mug vốn được ngân hàng phủ kém (xem phần đo tầm với).
Khi đặt vật xuống, các ngón duỗi hết (giữ nguyên góc xoay ngón cái) rồi mới rút tay. Nếu chỉ mở về
dáng chữ C thì ngón cái có lúc quẹt đổ lon khi rút tay.

Vật lý chạy nhanh khoảng 11 lần thời gian thực, nên viewer luôn theo kịp thời gian thực.

Chỉnh nhanh ở đầu file: `TABLE_TOP`, `TABLE_X`, `TABLE_Y` (bàn), `START_*` (chỗ xếp vật và bóng lúc mở),
`START_POSE_NAME`, `TIME_SCALE` (độ chậm của chuyển động), `OBJECTS` (vật mặc định).

## Đo tầm với (`reachability.py`)

Vật đặt trên bàn trước robot: 12 chỗ (x 0.30–0.46 m trước hông, y −0.40…−0.04 m, âm = bên phải)
× 8 hướng xoay. Với mỗi cách cầm của ngân hàng (chính + dự bị) có tư thế lấy lên đúng tư thế vật đang nằm:

1. Nhân bản cách cầm theo đối xứng của vật (xoay quanh trọng tâm), chỉ giữ bản sao giữ nguyên quan hệ với
   bàn. Lon đứng: mọi góc quanh trục (24 mẫu); lon nằm: cầm từ đầu bên kia; cốc có quai: chỉ 1 bản.
2. Đưa cả tập bản sao cho cuRobo làm **một tập đích**: IK chỉ cần tới được một bản.
3. IK có kiểm tra tự va chạm, tay ở dáng chữ C (dáng lúc tiếp cận). Chạy hai lần: có bàn và bỏ bàn,
   để phân biệt "bàn cản" với "cánh tay không tới".

Vật không tính là vật cản ở bước này, vì ngân hàng đã kiểm tay–vật rồi. Ở đây chỉ kiểm điểm cầm;
đường tiếp cận và điểm thả là việc của bộ lập quỹ đạo.

### Kết quả (2026-11-23)

Độ cao bàn quyết định (lon bia, tỉ lệ cặp cách cầm × chỗ đặt với tới được):

| Bàn | 0.80 m | 0.90 m | 0.95 m | **1.00 m** | 1.05 m | 1.10 m |
|---|---|---|---|---|---|---|
| với tới | 24% | 52% | 69% | **84%** | 84% | 83% |

Ở 0.90 m, lon đứng chỉ với tới 3/12 cách cầm. Các kiểu cầm ngang (cẳng tay nằm ngang) cần khuỷu tay thấp
hơn mức cánh tay H1-2 hạ được. Mặc định đặt **bàn 1.00 m**.

Ở bàn 1.00 m, số chỗ × hướng có ít nhất một cách cầm với tới:

| Vật | Tư thế | Có ít nhất 1 cách cầm |
|---|---|---|
| beer_can | nằm | 96/96 |
| beer_can | đứng | 96/96 |
| mug | nằm 1 | 77/96 |
| mug | nằm 2 | 55/96 |
| mug | úp ngược | 64/96 |
| mug | đứng | 4/96 (ngân hàng chỉ có 1 cách cầm) |

Vật không đối xứng cần ngân hàng có nhiều hướng tiếp cận hơn: chỉ 10 cách cầm tốt nhất thì không đủ phủ
mọi hướng đặt vật.

### Đã chốt cho bước lập quỹ đạo

- Cấu hình cuRobo bỏ qua va chạm giữa các khâu đứng yên với nhau. Nếu không, các quả cầu cổ tay trái
  (tay buông) chồng lên hông trái, làm mọi tư thế đều bị coi là va chạm.
- Lúc tay buông, ngón cái ở dáng chữ C chạm hông phải (theo quả cầu). Vì vậy tay **thả lỏng** khi nghỉ
  và khi di chuyển tới trước bàn, rồi mới mở chữ C ở điểm chờ trước khi tiếp cận.
