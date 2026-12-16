# grasp_bank — ngân hàng cách cầm

> **Trạng thái:** đã xong bước 0–4. Một lệnh chạy hết, ra `bank/<vật>/bank.json` (ngân hàng) trong khoảng 9 phút mỗi vật.

**Đầu vào:** một vật bất kỳ (mesh và khối lượng).
**Đầu ra:** các cách cầm tốt nhất, lưu thành ngân hàng.

Mỗi cách cầm ghi rõ nó dùng được để lấy vật ở tư thế nào và đặt xuống ở tư thế nào. Phần cầm–đặt sau này (H1-2 + cuRobo, thư mục `robot_sim/`) chỉ cần đọc ngân hàng này.

Hệ thống **không định nghĩa sẵn "đứng" hay "nằm"**. Vật nằm yên trên bàn được ở những tư thế nào là do hệ thống tự tính, đối xứng cũng tự tìm. Khối trụ chỉ là một trường hợp.

Thư mục này tách hẳn khỏi `grasp_opt/`: không import gì từ đó, chỉ dùng chung mô hình tay trong `hands/`.

```
python grasp_bank/add_object.py path/to/thing.obj --name thing --mass 0.2   # khai báo vật mới → objects/thing/poses.json
python grasp_bank/add_object.py grasp_opt/objects/mug --name mug --mass 0.35 # nhập cả thư mục (model.obj + các khối lồi)
python grasp_bank/add_object.py --name beer_can                              # vật đã có: tính lại các tư thế
python grasp_bank/build_bank.py beer_can                     # bước 0–4 → bank/beer_can/bank.json
python grasp_bank/build_bank.py beer_can --skip1             # bỏ bước 1 (dùng candidates.npz đã lưu)
python grasp_bank/build_bank.py beer_can --skip1 --skip2     # chỉ chạy bước 3–4
python grasp_bank/build_bank.py beer_can --skip1 --skip2 --skip3   # chỉ chạy bước 4
python grasp_bank/view_bank.py beer_can                      # ngân hàng: các cách cầm của mỗi chuyển đổi + dự bị
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --all   # viewer: xem lại 30 lần xác nhận
python grasp_bank/view_bank.py beer_can --grasp c27 --tr 1-1 --rerun # chạy lại, so với số đã lưu
```

---

## 1. Phân tích vật (đã làm: `core/objects.py`)

**Vật đặt trong** `objects/<tên>/` gồm:
- `model.obj`;
- `model_collision_*.obj` (các phần lồi, không bắt buộc);
- `info.json` (khối lượng, màu, vật liệu).

**Khối lượng và trọng tâm:** tính từ mesh nếu mesh kín. Nếu là mesh quét bị hở thì tính từ bao lồi.

**Đối xứng:** thử xoay quanh các trục ứng viên đi qua trọng tâm.
- Các trục ứng viên gồm: trục quán tính, pháp tuyến các mặt lớn của bao lồi, và tích có hướng của chúng.
- Một phép xoay được coi là đối xứng nếu bề mặt sau khi xoay vẫn nằm trùng lên bề mặt cũ.
- Kết quả có hai loại:
  - **xoay tự do** (vật tròn xoay);
  - **xoay bậc k** (mỗi 360°/k độ).

**Tư thế nằm yên:**
- Thả vật theo 4000 hướng trọng lực khác nhau. Mỗi lần, vật lăn trên bao lồi cho tới khi trọng tâm rơi vào trong mặt đáy.
- Tỉ lệ số lần dừng ở mỗi mặt là **xác suất** của tư thế đó.
- **Góc nghiêng** (nghiêng bao nhiêu độ thì đổ) là độ vững.
- Các mặt tương đương nhau qua đối xứng được gộp thành một nhóm.
- Bỏ các tư thế đổ ngay khi nghiêng dưới 5°.
- Xác suất thấp **không** phải lý do để bỏ: cốc ít khi tự rơi xuống mà đứng thẳng, nhưng robot vẫn cố ý đặt nó đứng.

Kết quả thử:

| Vật | Đối xứng tìm được | Tư thế nằm yên tìm được |
|---|---|---|
| `beer_can` | xoay tự do quanh trục + lật đầu–đuôi | nằm (87%, lăn tự do quanh trục), đứng (13%) |
| rubik | bậc 4 quanh 3 trục | 1 nhóm (6 mặt gộp lại) |
| mug (quét) | không | nằm nghiêng 2 phía, úp miệng, đứng, nằm quai chĩa lên |
| link2 | không | 2 mặt phẳng lớn, 1 cạnh |

### 1a. Khai báo vật mới: `add_object.py` → tư thế đặt sẵn `poses.json`

Mỗi vật được khai báo một lần:
1. Nhập mesh: một file `.obj` hoặc một thư mục có `model.obj`.
   - Đơn vị tự đoán (lớn hơn 1.5 thì coi là mm). `--up y` dùng cho file xuất kiểu Y-up.
   - Khối lồi va chạm giữ nguyên nếu thư mục đã có, nếu không thì tách bằng CoACD.
   - Đặt đáy vật ở z = 0.
2. Khối lượng: lấy từ `--mass`, nếu không có thì lấy số đã có trong `info.json`, cuối cùng mới ước từ thể tích × khối lượng riêng.
3. Tìm đối xứng và các tư thế nằm yên như mục 1.
   - Các mặt tương đương qua đối xứng gộp thành một tư thế, nên số phép thử giảm hẳn: lon có 2 tư thế, rubik có 1.
   - Bỏ tư thế nghiêng **dưới 8°** đã đổ (`MIN_TILT_DEG`), trừ khi vật lăn tự do được ở tư thế đó (lon nằm).
   - Giữ **tối đa 6 tư thế**, ưu tiên xác suất × độ vững.
4. Ghi `objects/<vật>/poses.json` và ảnh `poses.png`.
   - Tên tự đặt theo hướng của vật trong file gốc: đứng (như trong file), úp ngược, nằm, nghiêng. Có đánh số khi trùng tên.
   - **Sửa tay được:** `"name"` để đổi tên, `"use": false` để bỏ một tư thế. Id giữ nguyên.

Mọi bước sau (`build_bank.py`) đọc `poses.json`. Nếu vật chưa có file này, các bước sau tự tính (tối đa 6 tư thế).

| Vật | Đối xứng tìm được | Tư thế trong `poses.json` |
|---|---|---|
| `beer_can` | xoay tự do + lật | nằm (lăn tự do), đứng |
| `mug` (cốc có quai) | không | nằm 1 / nằm 2 (quai chạm bàn bên phải / trái), úp ngược, đứng |
| `rubik` | bậc 4 theo 3 trục | mặt bất kỳ (6 mặt gộp một) |
| `cup_small` (cốc không quai) | xoay tự do + lật | nằm, đứng |
| `link2` | không | 2 mặt lớn |

## 2. Luật cổ tay tay phải (đã làm: `core/hand.py`)

**Chỉ xét khung lòng bàn tay, không bao giờ xét ngón tay.** Ngón cái co xuống dưới lòng bàn tay để đối diện ngón trỏ là bình thường. Thứ bị cấm là **cả bàn tay lật ngược** quanh cẳng tay, ví dụ cầm cốc từ bên cạnh mà ngón út ở trên, ngón cái ở dưới.

Ba luật, tính theo phương thẳng đứng của từng tư thế nằm yên:

| Luật | Điều kiện | Giải thích |
|---|---|---|
| Lòng bàn tay | không ngửa lên quá ngưỡng (`PALM_UP_MAX`) | |
| Cẳng tay | không chĩa xuống quá ngưỡng (`ELBOW_DOWN_MAX`) | khuỷu tay không thể thấp hơn bàn tay, vì thế là khuỷu nằm dưới mặt bàn |
| Góc xoay quanh trục ngón tay | trong khoảng **−120° … +90°** | 0° = mép ngón cái ở trên (cầm cốc bình thường); −90° = úp lòng bàn tay; +90° = ngửa; 180° = lật ngược |

Khi các ngón chĩa gần thẳng đứng, góc xoay phụ thuộc vào chỗ robot đứng. Lúc đó ngân hàng không xét luật này, để IK của cánh tay H1-2 quyết định khi chạy.

Ảnh `bank/<vật>/review/wrist_rule.png` cho thấy từng trường hợp:
- cùng một chỗ đặt lòng bàn tay, xoay mỗi lần 45°;
- thêm một kiểu nhón từ trên với ngón cái co xuống dưới (hợp lệ).

**Lỗi lật ngược của bản cũ đến từ đâu:**
- [`wrist_ok()`](../grasp_opt/demo_grasp.py#L62) không xét góc xoay của bàn tay quanh trục ngón.
- [`sample_pinch_specs()`](../grasp_opt/demo_grasp.py#L1166) sinh cả hai thứ tự ngón trỏ/giữa.

## 3. Tìm cách cầm (chưa làm)

Giữ khung 5 bước của `grasp_opt`:

1. Sinh tư thế tay quanh vật.
2. Khép từng ngón trong MuJoCo để ra điểm chạm.
3. Giải bài toán lực.
4. Tìm đường tiếp cận.
5. Mô phỏng có nhiễu.

Phần thay đổi so với bản cũ nằm ở các mục dưới đây.

**Sinh ứng viên, chung cho mọi vật:**
- Các biến:
  - hướng tiến vào (rải đều trên mặt cầu quanh vật);
  - góc xoay tay quanh hướng đó (mỗi 15°);
  - điểm ngắm (lưới trên hình chiếu của vật);
  - dáng ngón mở;
  - khoảng hở lòng bàn tay (≥ 3 mm).
- Đối xứng thu nhỏ lưới:
  - vật tròn xoay chỉ cần các hướng trong một nửa mặt phẳng chứa trục;
  - vật có đối xứng bậc k chỉ cần 1/k số hướng.

**Kiểu cầm** được xác định *sau khi khép ngón*, theo những ngón chạm vật. Chỉ có kiểu nhón, lòng bàn tay không chạm. Thứ tự ưu tiên:
1. 5 ngón đối diện;
2. 4 ngón;
3. nhón 3;
4. nhón 2.

**Mỗi cách cầm được kiểm với mọi tư thế nằm yên:**
- tay cách bàn;
- luật cổ tay;
- đường tay vào kiểm ở tư thế lấy, đường tay rút kiểm ở tư thế đặt.

Nếu tư thế lăn tự do được, chọn góc lăn tốt nhất cho từng cách cầm.

**Một chuyển đổi i → j** chỉ được gắn cho cách cầm khi đủ ba điều kiện:
- cách cầm hợp lệ ở cả tư thế i và tư thế j;
- bài toán lực vẫn giữ được khi trọng lực xoay dần từ hướng của i sang hướng của j;
- mô phỏng đạt điểm.

### 3a. Ưu tiên cách cầm giống người

Mỗi ứng viên có một **điểm giống người** (0–1). Điểm này tính ngay sau bước lọc nhanh, trước mọi bước tốn thời gian, và dựa trên:

| Tiêu chí | Giống người khi |
|---|---|
| Kiểu cầm | 5 ngón đối diện > 4 ngón > nhón 3 > nhón 2 |
| Ngón cái | đối diện các ngón kia gần 180° |
| Hướng ngón | hàng ngón chạy dọc chiều dài của vật, ngón vòng quanh chiều ngang hẹp (như cầm lon, chai, cán) |
| Chỗ cầm | **gần trọng tâm**: trọng tâm nằm gần **đường ép** (nối điểm chạm ngón cái với tâm các ngón kia); trọng số 0.20 |
| Cổ tay | góc xoay gần tư thế tự nhiên (0° … −45°), không úp hay ngửa cực đoan |
| Hướng vào | từ bên cạnh hoặc chếch từ trên, hơn là thẳng từ trên xuống |
| Lòng bàn tay | sát vật (hở vài mm), không chỉ chạm bằng đầu ngón từ xa |

Điểm giống người được dùng ở ba chỗ:
- **Thứ tự thử:** kiểm tra chính xác và mô phỏng đều chạy theo thứ tự điểm giống người giảm dần, có giữ độ đa dạng. Cách giống người chắc chắn được thử. Cách khác người chỉ được thử bằng thời gian còn lại, hoặc khi cách giống người không đạt.
- **Xếp hạng cuối:** trong số các cách đã đủ chắc (điểm mô phỏng ≥ ngưỡng), cách giống người hơn xếp trước. Dưới ngưỡng thì xếp theo điểm mô phỏng.
- **Khi chạy thật:** cùng thứ tự đó (xem mục 5).

**Để sau (ghi chú từ lần duyệt ảnh 2026-11-22):**
- **Kiểu được coi là giống người nhất:** cách cầm lon đứng mà bàn tay gần **vuông góc 90°** với thân trụ. Đó là ô #10 của lần chạy đó: vào ngang, cổ tay roll 0°, lòng bàn tay hở 25 mm. Điểm giống người phải cho kiểu này cao nhất, nhưng hiện mới được 0.91.
  - Lý do bị thấp: luật chấm đang trừ điểm khi lòng bàn tay hở xa.
  - Cần sửa: thưởng khi bàn tay vuông góc với trục dài của vật, và không trừ khoảng hở tới khoảng 25 mm.
- **Lon nằm chưa có kiểu tương tự:** chưa có cách cầm nào mà tay vuông góc với thân như vậy. Các cách hiện có đều khá nghiêng hoặc cầm gần đầu lon.
  - Một phần lý do: luật cổ tay chấm theo kiểu cầm từ bên cạnh, nên úp lòng bàn tay từ trên (roll −90°) bị điểm thấp dù với cầm từ trên thì đó là tư thế tự nhiên.
  - Không phải lỗi nếu các cách nghiêng đó cầm chắc hơn. Sẽ xem lại sau khi có điểm mô phỏng.
- **Pipeline video người → sim:** sẽ có một pipeline riêng đi từ video tay người sang sim. Khi đó có thể chấm điểm giống người theo từng vật bằng dữ liệu cầm thật, thay cho các luật tự đặt ở trên. Hiện tại chưa làm.

### 3b. Mô phỏng và điểm số

Mỗi lần chạy diễn tả đúng việc cánh tay sẽ làm:
- tiến vào → khép ngón → siết → nhấc lên;
- **xoay một vòng 360° quanh trục cổ tay** để kiểm giữ chắc (như bản cũ);
- xoay vật sang tư thế đích → mang đi → hạ xuống → mở ngón → rút tay.

Nhiễu ngẫu nhiên gồm vị trí vật, ma sát, khối lượng và sai số đặt tay.
- Lần sàng: 1 lần chạy chuẩn + 8 lần có nhiễu cho mỗi chuyển đổi, như bản cũ.
- Xác nhận cuối: 30 lần.

**Phép lắc mạnh** (thêm 2026-11-23). Đặt sau phép xoay 360°. Lắc 2 Hz, mỗi chiều một chu kỳ: lên–xuống, theo x, theo y. Gia tốc đỉnh 2.6 / 2.0 / 2.0 m/s², đúng mức đã chốt cho cánh tay. Trước đó mô phỏng chỉ tạo gia tốc khoảng 1.4 m/s², nên chưa thật sự kiểm được việc tuột khi di chuyển mạnh.

**Điểm một lần chạy:** bắt đầu từ 100, trừ dần theo những gì đo được.

| Đo được | Trừ |
|---|---|
| Rơi vật, tay chạm bàn, lòng bàn tay chạm vật, hoặc vật không về đúng tư thế đích | lần chạy = 0 điểm |
| Vật trượt trong tay (vị trí vật so với bàn tay, từ lúc siết xong tới trước khi thả) | 2 điểm/mm, 1 điểm/độ |
| Điểm chạm trượt trên mặt vật (trung bình các ngón) | 2 điểm/mm |
| Một ngón mất tiếp xúc giữa chừng | 10 điểm |
| Vật bị đẩy khi khép ngón | 1 điểm/mm |
| Đặt lệch khỏi điểm đích | 1 điểm/mm, 2 điểm/độ |
| Tay cách bàn dưới 10 mm | 1 điểm cho mỗi mm thiếu |

**Điểm của một cách cầm** cho mỗi chuyển đổi = trung bình các lần chạy, trong đó **1/3 số lần tệ nhất được tính gấp đôi**. Cách cầm đều tay sẽ hơn cách lúc rất tốt lúc tuột.

Các hệ số trên nằm ở đầu file và chỉnh được.

**Xếp hạng cách cầm** cho mỗi chuyển đổi (`sim.rank_key`):
1. Xếp trước nhất là cách **cầm giữa** và thành công **mọi** lần chạy. "Cầm giữa" nghĩa là trọng tâm cách đường ép không quá 1/4 nửa chiều dài vật.
2. Sau đó xếp theo *điểm xếp hạng*: điểm đo được trừ 0.5 cho mỗi mm trọng tâm lệch khỏi đường ép quá 10 mm.
3. Cuối cùng là điểm giống người.

Vì sao đo bằng đường ép: vật bị xoay tuột quanh chính đường này, với mô-men bằng trọng lượng nhân khoảng cách. Lúc đầu tôi đo khoảng cách tới tâm các điểm chạm, nhưng tâm đó bị kéo lệch khoảng 20 mm về phía 4 ngón (một bên 4 ngón, một bên chỉ ngón cái), nên không cách nào được tính là cầm giữa.

Chỉ xếp lại, không chạy lại mô phỏng: `build_bank.py <vật> --rerank`.

### 3c. Bước 1 đã làm (`core/candidates.py`, `core/human.py`, `core/torch_geom.py`)

1. **Đặt lòng bàn tay.** Đặt lòng bàn tay lên vật dọc theo đường ngắm (dò theo SDF), rồi lùi ra đúng bằng khoảng hở.
2. **Ngón cái: luôn thử tay chữ C trước.** Ngón cái xoay hết cỡ để đối diện các ngón kia, ngón duỗi, tạo hình chữ C.
   - Tư thế tay chỉ dùng được nếu ở tư thế cầm cuối cùng ngón cái chưa chạm vật.
   - Các góc ngón cái nhỏ hơn (1.0 → 0.7 → 0.4, tức ngón cái khép dần vào cạnh bàn tay) chỉ là **dự phòng**. Chúng luôn được xếp **sau** mọi ứng viên tay chữ C, nên chỉ được thử khi tay chữ C không đạt.
3. **Lọc nhanh.** Loại tư thế tay nếu bàn tay mở cắm vào vật, ngón không với tới vật, hoặc không có tư thế nằm yên nào thoả cả khoảng cách tới bàn lẫn luật cổ tay.
   - Mỗi tư thế nằm yên được xét với mọi mặt bàn tương đương qua đối xứng.
4. **Khép ngón tới khi chạm** (theo SDF). Từ đó ra các ngón thật sự chạm (để xếp kiểu cầm) và **góc đối của ngón cái** (đo bằng pháp tuyến tại các điểm chạm).
   - Ngón cái chỉ được tính là đối diện khi nó **ép vào thân vật ngay giữa hàng ngón**. Nếu ngón cái vắt qua đầu vật (nắp lon, miệng cốc), cách cầm bị gắn nhãn "qua đầu vật" và mất điểm ngón cái. Cụ thể, hai điều kiện:
     - pháp tuyến tại điểm chạm của ngón cái gần vuông góc với hàng ngón;
     - hai đốt cuối của ngón cái không vượt quá đầu vật.
5. **Đường vào thẳng.** Không chỉ đẩy thẳng lòng bàn tay vào vật. Tay chữ C được thử trượt vào theo 5 hướng:
   - thẳng lòng bàn tay;
   - **dọc cẳng tay**;
   - **chéo**;
   - ngang về phía ngón út;
   - ngang về phía ngón cái.

   Với mỗi hướng, kiểm ở các vị trí cách tư thế cầm 1–7 cm. Tay phải không chạm vật và phải cách bàn của từng tư thế nằm yên. Đi ngược lại đường đó là đường rút tay sau khi đặt vật, nên một tư thế nằm yên chỉ dùng được khi có ít nhất một hướng thông.
6. **Xếp thứ tự** cho bước 2:
   - tay chữ C trước, dự phòng sau;
   - trong mỗi nhóm: giống người trước, bỏ các tư thế gần trùng nhau, xen kẽ theo nhóm tư thế dùng được.

Đo được trên máy này:

| Vật | Lưới | Qua lọc | Danh sách cho bước 2 | Tay chữ C trong danh sách | Ngón cái đối ≥ 150° trên thân | Thời gian |
|---|---|---|---|---|---|---|
| `beer_can` | 47.550 | 9.907 | 1.500 | 1.290 | 320 (221 kiểu 5 ngón) | 65 s |
| mug (không đối xứng, lưới giới hạn 60 nghìn) | 59.985 | 5.171 | 1.500 | 459 | 169 | 50 s |

**Đường vào thẳng lòng bàn tay** chỉ dùng được cho khoảng một nửa số ứng viên của lon (800/1500). Đường vào **dọc cẳng tay** hoặc **chéo** thì gần như ứng viên nào cũng dùng được (1478 và 1499 trên 1500).

Rút ra khi làm:
- **Vị trí vật trong lòng bàn tay.** Muốn cầm như ảnh lon bia, vật phải nằm lệch về phía **cổ tay** của lòng bàn tay khoảng 40–50 mm, vì gốc ngón cái nằm ở đó. Lưới điểm ngắm dọc theo ngón tay vì vậy trải từ −50 tới +25 mm.
- **Số luồng torch.** Dùng 4 luồng. 20 luồng chậm gấp 5 lần, vì các tensor ở đây nhỏ.

### 3d. Bước 2 đã làm (`core/checks.py`)

Bước này kiểm từng ứng viên theo thứ tự của bước 1, chạy song song 20 tiến trình và có giới hạn thời gian. Mọi khoảng cách đều đo bằng MuJoCo, trên đúng hình va chạm mà vật lý sẽ dùng.

1. **Tay chữ C mở ở tư thế cầm.** Tay không cắm vào vật. Ngón cái cách vật ≥ 2 mm. Lòng bàn tay cách vật ≥ 2 mm (khoảng hở 3 mm trừ 1 mm dung sai).
2. **Khép từng ngón một** cho tới khi chạm lần đầu. Các điểm chạm đầu tiên đó chính là điểm cầm, ghi lại cả đốt nào chạm, vị trí và pháp tuyến.
3. **Đo lại trên điểm chạm thật:** kiểu cầm, góc đối của ngón cái, và luật ngón cái ép vào thân (không vắt qua đầu vật).
4. **Bàn.** Ở mỗi tư thế nằm yên, tay phải cách bàn ≥ 6 mm, cả lúc mở lẫn trong khi khép.
5. **Đường vào.** Kiểm lại bằng MuJoCo các hướng mà bước 1 đã thấy thông, ở các vị trí 0–10 cm trước tư thế cầm.
6. **Bài toán lực**, tính cho từng chuyển đổi i → j, như `force_lp` của `grasp_opt`: một bộ lực siết cố định cho cả nhiệm vụ.
   - Tải gồm:
     - trọng lực ở tư thế i và ở tư thế j, kèm gia tốc khi mang vật;
     - xoay 360° quanh cổ tay ở cả hai tư thế;
     - trọng lực xoay dần từ i sang j trên đường đi.
   - Bài toán lực chỉ dùng để **chấm độ chắc** và **tính lực siết**, không dùng để loại. Có bốn mức:
     - **chắc**: giữ được mọi tải, có dư;
     - **vừa đủ**: giữ được nhưng không còn dư;
     - **chỉ giữ tĩnh**: giữ được khi để yên, xoay hoặc lắc thì có thể tuột;
     - **chưa chắc theo tính toán**: để mô phỏng quyết.
   - Chỉ loại khi các điểm chạm không ép cân bằng được vật.

Đo được:

| Vật | Kiểm | Qua | Tay chữ C + ngón cái đối ≥ 150° trên thân | Thời gian |
|---|---|---|---|---|
| `beer_can` | 1500 | 700 | 168 (125 kiểu 5 ngón) | 16 s |
| mug | 1500 | 379 | 51 (49 kiểu 5 ngón) | 26 s |

Lý do bị loại (lon): 428 điểm chạm không ép cân bằng được, 213 chạm bàn khi khép hoặc không còn đường vào, 134 ngón cái chữ C chạm vật trước khi khép, 25 tay mở cắm vào vật.

**Chưa có cách cầm nào được mức "chắc".** Phần lớn ở mức "chỉ giữ tĩnh": giữ được khi đứng yên và khi lắc lên xuống (dư 1.9–2.4 lần), nhưng tuột ở phép xoay 360° quanh cổ tay. Đây là đánh giá bi quan, vì bài toán lực có hai giới hạn:
- **Mỗi ngón chỉ được tính 1 điểm chạm** (lần chạm đầu tiên), trong khi khi siết thật ngón thường chạm bằng cả 2 đốt.
- **Không có lòng bàn tay đỡ**, vì các cách cầm đều là kiểu nhón.

`grasp_opt` cũng gặp đúng chuyện này: những cách cầm bị bài toán lực cảnh báo vẫn có thể đạt 9/9 trong mô phỏng. Vì vậy mô phỏng ở bước 3 sẽ quyết định.

Sau bước 3 nên xem lại hai điều:
- các ứng viên bị loại vì "không ép cân bằng được" có thật sự hỏng không (mô phỏng thử một mẫu nhỏ);
- có nên tính 2 điểm chạm mỗi ngón trong bài toán lực không.

### 3e. Bước 3 đã làm (`core/sim.py`, `view_bank.py`)

**Một lần chạy** (khoảng 10 s mô phỏng, chạy mất khoảng 0.5 s thật):
1. Vật nằm yên ở tư thế i.
2. Tay chữ C trượt vào theo hướng đã kiểm cho tư thế i (10 cm cuối).
3. Khép từng ngón có kiểm soát: khép tới khi chạm, rồi ép bằng lực siết của bài toán lực.
4. Nhấc lên 15 cm.
5. **Xoay 360° quanh cổ tay.**
6. Xoay vật quanh trọng tâm sang hướng của tư thế j.
7. Mang đi 20 cm.
8. Hạ xuống, dừng khi vật chạm bàn.
9. Mở ngón, rút tay theo hướng đã kiểm cho tư thế j.

Tay bay tự do: một khối mocap kéo gốc bàn tay qua mối hàn cứng, giống cổ tay robot. Ma sát: gỗ–bàn 0.4, đệm ngón–gỗ 0.7.

**Nhiễu** (cố định bởi seed; lần 0 là lần chuẩn, không nhiễu):
- vị trí vật ±3 mm, xoay ±3°;
- ma sát nhân 0.7–1.0;
- khối lượng nhân 1.0–1.2;
- sai số đặt tay ±1.5 mm / ±1.5°.

**Hai vòng chạy, có giới hạn thời gian:**
1. **Sàng:** mỗi chuyển đổi tối đa 150 cách cầm, mỗi cách 1 lần chạy chuẩn.
2. **Chấm điểm:** cách nào qua lần chuẩn thì chạy thêm 8 lần có nhiễu, tốt nhất trước.

Điểm tính theo mục 3b, đo ở **trọng tâm** của vật. Gốc toạ độ của mesh có thể nằm ở đáy vật, nên khi lật vật gốc tụt xuống và lúc đầu bị tính nhầm là rơi.

**Chạy lại:** `sims.json` lưu seed và số đo của từng lần. `view_bank.py --rerun` đã kiểm: 9/9 lần ra kết quả giống hệt.

Đo được:

Kết quả sau khi thêm phép lắc mạnh và ưu tiên cầm giữa (lần chạy 2026-11-23):

| Chuyển đổi | Đủ 9 lần | Chắc 9/9 | Xếp đầu |
|---|---|---|---|
| lon nằm → nằm | 67 | 12 | #90: 9/9, điểm 47, lệch tâm 10 mm (cầm giữa) |
| lon nằm → đứng | 13 | 0 | #65: 8/9, điểm 32, lệch tâm 33 mm |
| lon đứng → nằm | 11 | 1 | #65: 9/9, điểm 48, lệch tâm 33 mm |
| lon đứng → đứng | 85 | 26 | #27: 9/9, điểm 67, lệch tâm 10 mm (cầm giữa) |
| cốc: 10 chuyển đổi | | 6 chuyển đổi có cách 9/9 | (lần chạy trước khi thêm phép lắc) |

**Các chuyển đổi lật lon chưa có cách cầm giữa nào đạt 9/9.** Ứng viên tốt nhất trong số cầm giữa:
- nằm → đứng: #17, 7/9, lệch tâm 9 mm;
- đứng → nằm: #26, 7/9, lệch tâm 9 mm.

Vì vậy với hai chuyển đổi này, cách xếp đầu vẫn là cách cầm cao hơn (lệch 33 mm) nhưng chịu được cả phép lắc. Bước 4 (tinh chỉnh quanh các cách cầm giữa) là chỗ cải thiện.

Thời gian bước 3: khoảng 190 s (lon, có phép lắc). Tổng bước 1–3 khoảng 4.5–5 phút mỗi vật.

Rút ra khi làm:
- **Lực siết:** dùng cách chia của bài toán lực là tốt nhất (20/38 lần chuẩn thành công). Siết đều mạnh (ngón 0.7, ngón cái 1.0 N·m) chỉ được 11/38, vì lực lệch đẩy vật trượt ra.
- **Thất bại chủ yếu là rơi trong phép xoay 360°.** Khi trục cổ tay nằm nghiêng, trọng lực kéo vật theo mọi hướng so với bàn tay. Kiểu nhón không có lòng bàn tay đỡ chịu phép thử này kém hơn kiểu nắm của `grasp_opt`.
- **Các chuyển đổi có lật vật (đứng ↔ nằm) khó hơn nhiều** so với giữ nguyên tư thế.

### 3f. Bước 4 đã làm (`core/finalize.py`, `build_bank.stage4`)

1. **Tinh chỉnh** quanh hai nhóm cách cầm của mỗi chuyển đổi: 5 cách tốt nhất, và 5 cách cầm giữa chưa đạt 9/9. Mỗi cách sinh 12 biến thể:
   - **dịch cả bàn tay về phía trọng tâm** 35 / 70 / 100% khoảng cách từ đường ép tới trọng tâm (để cầm giữa hơn; dùng được cho mọi vật);
   - 9 biến thể lệch ngẫu nhiên ±3 mm và xoay tới 5°.

   Mỗi biến thể chạy lại bước 2 (kiểm tra MuJoCo) và bước 3 (9 lần mô phỏng).
2. **Chọn cách đi xác nhận.** Mỗi chuyển đổi lấy 12 cách đứng đầu, **khác nhau rõ** (điểm giữa lòng bàn tay cách nhau ≥ 15 mm, hoặc lệch nhau ≥ 20°, hoặc khác kiểu cầm). Cách khác nhau phải được lọc trước, vì các biến thể của cùng một cách cầm gần trùng nhau và sẽ chiếm hết suất xác nhận.
3. **Xác nhận:** mỗi cách chạy 30 lần với seed mới.
4. **Ngân hàng:**
   - **chính:** mỗi chuyển đổi tối đa 10 cách, thành công ≥ 80%, xếp theo `rank_key` (cầm giữa và ≥ 95% thành công lên trước);
   - **dự bị:** tối đa 10 cách cho cả vật, thành công ≥ 60%.

`bank.json` gồm:
- thông tin vật: khối lượng, trọng tâm, đối xứng, các tư thế nằm yên;
- giới hạn gia tốc đã kiểm (dùng cho cuRobo);
- mỗi cách cầm dưới dạng plan đầy đủ: tư thế tay trong hệ vật, dáng ngón, lực siết theo chuyển đổi, hướng vào/ra theo tư thế, độ lệch tâm, góc đối ngón cái;
- mỗi chuyển đổi: 30 lần xác nhận (seed và số đo) cùng 9 lần sàng.

Tên cách cầm: `c27` là cách #27 của bước 2; `r76v0` là biến thể 0 tinh chỉnh từ `c76`.

Kết quả với `beer_can` (bước 4 chạy 241 s; cả bước 1–4 khoảng 9 phút):

| Chuyển đổi | Ngân hàng | Đứng đầu |
|---|---|---|
| nằm → nằm | 8 cách | `r76v0`: 30/30, điểm 56, lệch tâm 9 mm (cầm giữa), là biến thể tinh chỉnh "dịch về trọng tâm" |
| nằm → đứng | **0 cách** | tốt nhất `c65`: 23/30 (77%), nằm trong dự bị |
| đứng → nằm | 3 cách | `c75`: 30/30, điểm 48, lệch tâm 30 mm |
| đứng → đứng | 10 cách | `c27`: 29/30, điểm 65, lệch tâm 10 mm (cầm giữa) |

Dự bị có 5 cách (chỉ 5 cách đạt ≥ 60%). Lệnh `view_bank.py --rerun` cho kết quả giống hệt ở cả 30 lần.

**Nằm → đứng: đã tìm ra lý do và sửa (2026-11-23).** Đo khoảng cách tay–bàn theo từng giai đoạn cho thấy cách cầm tốt nhất của chuyển đổi này (`c65`) không hề bị rơi. Nó thất bại 7/30 lần chỉ vì **lúc khép ngón để nhấc lon đang nằm**, đầu ngón áp út vòng xuống còn cách bàn 1–5 mm. Có hai lý do cộng lại:
- theo kế hoạch, ngón đó đã chỉ cách bàn 7.4 mm;
- sau khi chạm, ngón vẫn siết thêm, cộng với nhiễu ±3 mm.

Ngưỡng 5 mm lấy từ `grasp_opt` vì vậy loại cả những lần tay không hề chạm bàn.

Đã sửa (dùng được cho mọi vật):
1. **Chặn góc khép theo bàn** (`checks._finger_table_limits`). Với mỗi ngón và mỗi tư thế dùng được, bước 2 tính góc khép lớn nhất mà ngón còn cách bàn 6 + 2 mm. Khi mô phỏng (và sau này trên robot), ngón không khép quá góc này.
2. **Luật bàn khi mô phỏng:** **thất bại** khi tay vào gần bàn dưới **2 mm**, tức là thực tế đã chạm. Gần hơn 10 mm thì chỉ **bị trừ điểm** (1 điểm cho mỗi mm thiếu), nên cách cầm xa bàn vẫn được ưu tiên. Lúc lập kế hoạch vẫn yêu cầu 6 mm.

Kết quả sau khi sửa:

| Chuyển đổi | Ngân hàng | Đứng đầu |
|---|---|---|
| nằm → nằm | 8 | `r76v7` 30/30, cầm giữa |
| **nằm → đứng** | **3** (trước là 0) | `c65` 28/30 |
| đứng → nằm | 3 | `c26` 29/30, cầm giữa |
| đứng → đứng | 7 | `c27` 30/30, cầm giữa |

Ở vòng sàng, nằm → đứng vẫn rơi nhiều (khi nhấc và khi xoay 360°). Lý do: cầm lon nằm từ trên xuống chỉ giữ được bằng ma sát, vì bàn chặn không cho ngón luồn xuống dưới thân lon. Chỉ những cách cầm tốt nhất mới qua được.

## 4. Ngân sách thời gian: 5–10 phút cho một vật đơn giản

Máy có 20 luồng CPU. Mỗi bước có hạn thời gian và dừng khi hết giờ, giữ lại những gì đã có. Các bước luôn xử lý theo thứ tự điểm giống người. Tổng thời gian chỉnh bằng `--budget` (mặc định 600 s).

| Bước | Việc | Thời gian |
|---|---|---|
| 0 | Phân tích vật | vài giây |
| 1 | Lưới ứng viên + lọc nhanh (torch) + điểm giống người | ≤ 1 phút |
| 2 | Kiểm tra chính xác bằng MuJoCo cho khoảng 1000 ứng viên | khoảng 2 phút |
| 3 | Sàng bằng mô phỏng (9 lần mỗi chuyển đổi) cho khoảng 60 cách | khoảng 2 phút |
| 4 | Tinh chỉnh quanh các cách tốt nhất, rồi xác nhận 30 lần | khoảng 2 phút |

Vật có nhiều tư thế nằm yên chỉ mô phỏng các cặp giữa tối đa 4 tư thế tốt nhất.

## 5. Lưu kết quả, chạy lại, dùng khi chạy thật

**Lưu bao nhiêu:**
- **Chính:** mỗi chuyển đổi giữ tối đa 10 cách tốt nhất và khác nhau rõ (khác kiểu cầm, khác phía tiến vào, hoặc lệch đáng kể về vị trí hay góc).
  - Một cách cầm thường dùng được cho nhiều chuyển đổi. Với lon bia sẽ còn khoảng 15–30 cách riêng biệt.
- **Dự bị:** ít, tối đa khoảng 10 cách đã qua lần sàng mô phỏng nhưng không vào nhóm chính.

**Mỗi cách cầm lưu:**
- tư thế tay trong hệ toạ độ vật;
- dáng ngón lúc mở, lúc chạm, và lực siết từng động cơ;
- kiểu cầm, các ngón chạm, góc đối của ngón cái, điểm giống người;
- với mỗi tư thế nằm yên: dùng được không, khoảng cách tới bàn, góc xoay cổ tay, hướng vào và hướng rút, góc lăn;
- với mỗi chuyển đổi i → j:
  - điểm số;
  - **seed nhiễu và số đo của từng lần chạy**;
  - gia tốc đã kiểm (sẽ là giới hạn cho cuRobo).

Thêm vào đó là phiên bản MuJoCo và mã băm của file vật và file tay.

**Chạy lại** (`view_bank.py`): MuJoCo cho kết quả giống hệt nhau khi cùng phiên bản và cùng mô hình, nên seed đã lưu tái tạo đúng lần chạy đó.
- **Xem lại:** chọn cách cầm, chuyển đổi và số lần chạy. Viewer phát lại, hiện số đo, và vẽ điểm chạm dự kiến (xanh) cùng điểm chạm thật (đỏ).
- **Chạy lại tất cả:** so số đo mới với số đã lưu, để thấy ngay nếu mô hình hay code đã đổi.
- **Thêm seed mới:** đánh giá lại một cách cầm với nhiều lần chạy hơn.

**Khi chạy thật** (H1-2 + cuRobo):
1. Lấy các cách có nhãn đúng chuyển đổi, rồi nhân bản theo đối xứng.
2. Loại những cách sai luật tay phải trong thế giới thật (ví dụ cẳng tay đi vào từ bên trái).
3. cuRobo kiểm IK và va chạm cho mọi điểm của kịch bản.
4. Thử theo thứ tự: chắc trước, rồi giống người, rồi dễ cho cánh tay (khớp gần tư thế hiện tại, xa giới hạn khớp).
5. Cách đầu tiên lập được kế hoạch thì chạy. Nếu vật trượt thì chuyển sang cách tiếp theo.

## 6. Cấu trúc

```
grasp_bank/
  README.md
  add_object.py         khai báo vật: mesh → khối lồi, khối lượng, đối xứng, poses.json (≤ 6 tư thế)
  review_object.py      phân tích vật + ảnh duyệt luật cổ tay
  objects/<vật>/        đầu vào
  bank/<vật>/           đầu ra (review/ = ảnh duyệt)
  core/objects.py       mesh, khối lượng, đối xứng, tư thế nằm yên        [đã có]
  core/hand.py          hệ toạ độ tay, luật cổ tay, mô hình tay           [đã có]
  core/render.py        ảnh duyệt                                         [đã có]
  core/candidates.py    lưới ứng viên + lọc nhanh + khép ngón (torch)     [đã có]
  core/torch_geom.py    FK tay + SDF vật bằng torch (chép từ grasp_opt)   [đã có]
  core/checks.py        khép ngón, bài toán lực, đường vào/ra (MuJoCo)    [đã có]
  core/sim.py           mô phỏng chuyển đổi i → j, điểm số                [đã có]
  core/human.py         điểm giống người                                  [đã có]
  view_bank.py          xem / chạy lại kết quả đã lưu                     [đã có]
  build_bank.py         python grasp_bank/build_bank.py beer_can          [bước 0–4 đã có]
  core/finalize.py      biến thể tinh chỉnh, độ khác nhau, luật chọn ngân hàng [đã có]
```

Khi viết các bước sau, các khối dùng lại được sẽ chép từ `grasp_opt` rồi sửa:
- mô hình tay chạy bằng torch (`TorchHand`, `HullHand`), trường khoảng cách (SDF);
- `sweep_close`, `force_lp`, `plan_approach`.

Những phần sau bỏ hẳn: kiểu nắm có lòng bàn tay, chọn kiểu cầm theo khối lượng, tìm theo mức độ cao kèm dừng sớm.

## 7. Đã chốt

| Việc | Giá trị |
|---|---|
| `beer_can` | Ø65 × 115 mm, 0.3 kg, gỗ |
| Ma sát | gỗ–bàn ≈ 0.4; đệm ngón cao su–gỗ ≈ 0.7, đặt riêng cho từng cặp tiếp xúc |
| Gia tốc khi mang vật | như bản cũ: ±2.6 m/s² theo chiều đứng, ±2 m/s² theo chiều ngang |
| Tay cách bàn | lập kế hoạch ≥ 6 mm (`TABLE_CLEAR`); ngón không khép quá mức còn cách bàn 8 mm; mô phỏng: thất bại khi < 2 mm, trừ điểm khi < 10 mm |
| Khoảng hở lòng bàn tay tối thiểu | 3 mm |
| Luật cổ tay | như mục 2 (đã duyệt bằng ảnh) |
