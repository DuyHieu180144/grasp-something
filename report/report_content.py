"""Text of the grasp-something report (Vietnamese).  Used by build_report.py."""


def write(d):
    d.title("Báo cáo: grasp-something — tay Inspire tự tìm cách cầm vật như thế nào")
    d.meta("Dự án: grasp-something · Tay: Inspire Hand (phải) · Mô phỏng: MuJoCo 4.0 · Code: grasp_opt/\n"
           "Họ và Tên: Đào Duy Hiếu · Ngày: 19/11/2026")

    # ======================================================================= PHẦN A
    d.part("PHẦN A. CÁCH GRASP-SOMETHING HOẠT ĐỘNG", first=True)

    # ----------------------------------------------------------------------- 1
    d.h2("1. Tóm tắt")
    d.bullets([
        "**Bài toán:** một vật đơn giản (cốc, hộp, thanh) đứng trên bàn. Tay Inspire phải tự tìm cách cầm, nhấc lên "
        "20 cm, xoay 360° quanh cổ tay, mang sang phải 20 cm và đặt xuống.",
        "**Đầu vào:** mô hình tay, file OBJ và khối lượng của vật. **Đầu ra:** 3 tư thế tay tốt nhất ở cùng một chỗ "
        "cầm. Mỗi tư thế có điểm chạm của từng ngón, lực bóp và đường đưa tay vào, đã được chạy thử trong mô phỏng.",
        "**Cách làm:** không giải một bài tối ưu. Planner làm theo kiểu phễu: sinh rất nhiều tư thế tay → loại nhanh "
        "các tư thế hỏng → kiểm tra chính xác trong MuJoCo → mô phỏng vật lý nhiều lần → giữ lại cái cầm chắc nhất.",
    ])
    d.fig("d_flowchart.png", "Sơ đồ tổng. Số trong vòng tròn là số mục ở Phần A. Xám: đầu vào; tím: quyết định "
          "trước khi tìm; cam: vòng tìm; xanh lá: kiểm chứng và kết quả. Chữ dưới mỗi khối là thứ khối đó làm ra.")
    d.table("Các khối chính và nơi chúng nằm trong code.", ["Khối", "File · hàm", "Làm gì"], [
        ["Mô hình tay", "hands/hand_models.py, hands/inspire/*.xml", "Nạp tay Inspire cho MuJoCo"],
        ["Mô hình vật", "add_object.py, make_cylinder.py", "OBJ → mảnh lồi, khối lượng, tư thế đứng"],
        ["Cảnh, mô phỏng", "scene.py · build, run_task", "Bàn, vật, tay; kịch bản nhấc–xoay–đặt"],
        ["Lập kế hoạch", "run_demo_grasp.py · main, search_band", "Chọn kiểu cầm, chọn độ cao, chấm điểm"],
        ["Sinh, loại tư thế", "demo_grasp.py · sample_*, prescreen", "Sinh tư thế tay, loại nhanh bằng torch"],
        ["Kiểm tra chính xác", "demo_grasp.py · Evaluator", "Điểm chạm, luật, lực bóp, đường đi vào"],
    ], [1.2, 2.2, 2.4])
    d.fig("d_funnel.png", "Phễu của một lần chạy thật (cup_small): từ 2 412 tư thế tay còn lại 3. Phần tốn thời gian "
          "nhất là kiểm tra chính xác trong MuJoCo.")

    # ----------------------------------------------------------------------- 2
    d.h2("2. Mô hình bàn tay")
    d.p("Tay Inspire phải lấy từ file URDF của bộ dex-urdf, chuyển sang định dạng MJCF để MuJoCo đọc "
        "(`hands/inspire/inspire_hand_right.xml`). Mỗi khâu của tay có hai lớp hình:")
    d.bullets([
        "**Lớp hiển thị (visual):** mesh chi tiết, chỉ để nhìn.",
        "**Lớp va chạm (collision):** hình đơn giản hơn (lòng bàn tay là hình trụ và hộp, ngón là mesh lồi). Mọi phép "
        "tính chạm trong dự án, cả lúc lập kế hoạch lẫn lúc mô phỏng, chỉ dùng lớp này.",
    ])
    d.fig("r_hand.png", "Cùng một tư thế tay. Trái: lớp hiển thị. Phải: lớp va chạm. Mũi tên là hệ trục gốc tay "
          "(dùng chung với dex-retargeting).", width=6.2)
    d.key("**Mỗi ngón chỉ có 1 motor.** Tay có 12 khớp nhưng chỉ 6 motor (4 ngón, ngón cái gập, ngón cái xoay). "
          "Các đốt còn lại đi theo motor theo tỉ lệ cố định ghi trong file mô hình. Vì vậy khi ngón khép, đầu ngón chỉ "
          "đi trên một đường cong cố định. Mục 9 dựa vào đúng tính chất này để tìm điểm chạm.")
    d.src("hands/hand_models.py; hands/inspire/inspire_hand_right.xml; scene.py · hand_only_model. "
          "Mô hình gốc: dex-urdf (github.com/dexsuite/dex-urdf).")

    # ----------------------------------------------------------------------- 3
    d.h2("3. Mô hình vật")
    d.p("Vật đi vào từ một **file OBJ** (lưới tam giác mô tả bề mặt vật). `add_object.py` đọc file, đổi đơn vị, đặt "
        "vật lên bàn, rồi chuẩn bị ba thứ:")
    d.bullets([
        "**Mảnh lồi để tính va chạm.** Một khối là **lồi** khi nối hai điểm bất kỳ bên trong nó thì cả đoạn thẳng "
        "vẫn nằm trong khối: hộp, trụ, quả cầu là khối lồi; cái cốc (có lòng, có quai) thì không. MuJoCo chỉ tính va "
        "chạm giữa các khối lồi: đưa cho nó một mesh lõm, nó sẽ tự thay bằng **bao lồi** (lớp vỏ lồi bọc ngoài cùng), "
        "lấp kín lòng cốc và lỗ quai. Vì vậy vật được chia thành nhiều mảnh lồi ghép lại bằng **CoACD** (Approximate "
        "Convex Decomposition: công cụ tự cắt một mesh lõm thành ít mảnh lồi nhất mà vẫn sát hình gốc).",
        "**Khối lượng và tư thế đứng:** khối lượng lấy theo số người dùng đưa vào; vật được thả xuống bàn trong "
        "MuJoCo để biết nó đứng yên ở tư thế nào.",
        "**SDF (signed distance field):** một bảng 3D, mỗi ô ghi khoảng cách từ điểm đó tới bề mặt vật (âm = nằm "
        "trong vật). Có bảng này thì hỏi khoảng cách của hàng chục nghìn điểm cùng lúc rất nhanh (dùng ở mục 8).",
    ])
    d.fig("r_object.png", "Cốc mug. Trái: file OBJ hiển thị. Giữa: 32 mảnh lồi, mỗi màu một mảnh. Phải: lát cắt SDF "
          "qua quai cốc; đường đen là bề mặt.")
    d.fig("r_hull.png", "Vì sao không đưa thẳng file OBJ vào làm hình va chạm. ① 32 mảnh lồi giữ đúng hình cốc. "
          "② Một mesh nguyên khối bị MuJoCo thay bằng bao lồi, lấp kín lòng cốc và quai. ③ SDF thì cố ý lấp lòng cốc: "
          "thành cốc chỉ dày ~4 mm, bước lọc nhanh không được để ngón nào lọt qua.")
    d.p("Nếu vật **đã có sẵn file va chạm** đi kèm (như mug, có sẵn 32 file `model_collision_*.obj`), planner dùng luôn. "
        "Chỉ khi chỉ có một file OBJ thì `add_object.py` mới tự tạo bằng CoACD. Vật đơn giản (trụ, hộp) tạo nhanh bằng "
        "`make_cylinder.py`, `make_box.py`.")
    d.src("add_object.py; make_cylinder.py; grasp_optimizer.py · ObjectField; demo_grasp.py · load_field. "
          "CoACD: Wei et al., SIGGRAPH 2022. Mug: Google Scanned Objects (Downs et al., ICRA 2022). "
          "MuJoCo docs: Modeling › mesh (va chạm dùng bao lồi của mesh).")

    # ----------------------------------------------------------------------- 4
    d.h2("4. Cảnh, nhiệm vụ và luật")
    d.bullets([
        "**Cảnh:** một cái bàn, vật đứng ở A, đích B cách A 20 cm về bên phải (+x). Tay \"thả nổi\": gắn vào một điểm "
        "điều khiển qua một khớp cứng, chưa có cánh tay robot.",
        "**Ma sát:** là thông số chung, đặt một lần cho **mọi vật**: 0,7 (cỡ nhựa, gốm), không đo riêng từng vật. Đầu "
        "ngón bọc cao su nên đặt 0,9; lòng bàn tay là nhựa cứng. MuJoCo lấy số lớn hơn của hai mặt chạm, nên chỗ ngón "
        "chạm vật là 0,9, chỗ lòng bàn tay chạm vật là 0,7.",
        "**Bàn tay luôn cách mặt bàn ≥ 6 mm** khi lập kế hoạch, và ≥ 5 mm suốt lúc mô phỏng. Luật cứng, không tự nới.",
        "**Luật tay phải:** đây là tay phải, sau này gắn trên một cánh tay robot đặt bên phải vật. Planner bỏ những tư "
        "thế cánh tay không làm được: tay đi vào từ phía bên trái vật; lòng bàn tay ngửa lên; cổ tay phải chúc xuống "
        "dưới mặt bàn. Tay chỉ đi vào từ phải, trước, sau hoặc từ trên xuống.",
    ])
    d.fig("r_scene.png", "Trái: cảnh mô phỏng, tay đang ở tư thế chuẩn bị. Phải: các hướng tay được đi vào (nhìn từ "
          "trên xuống); mỗi vạch là một hướng planner thử, cộng thêm hướng thẳng từ trên xuống.")
    d.src("scene.py · build, configure, MU_OBJ, MU_FINGER; grasp_default.json; demo_grasp.py · wrist_ok, "
          "approach_dirs, TABLE_CLEAR.")

    # ----------------------------------------------------------------------- 5
    d.h2("5. Chọn kiểu cầm: nắm hay nhón")
    d.bullets([
        "**Nắm:** lòng bàn tay áp vào vật, ngón cái + trỏ + giữa (và áp út, út nếu với tới) ôm quanh vật.",
        "**Nhón:** chỉ dùng đầu ngón, lòng bàn tay không chạm vật. Nhón 3 ngón: ngón cái kẹp đối với trỏ + giữa. "
        "Nhón 2 ngón (cái đối trỏ) chỉ dùng khi vật quá nhỏ cho 3 ngón, hoặc mọi cách 3 ngón đều hỏng.",
    ])
    d.p("Planner so bề rộng vật với tay: vật rộng 20–75 mm thì tay nắm được, rộng tới 100 mm thì nhón được. Vừa cả hai "
        "thì xét khối lượng: nhẹ (≤ 0,4 kg) thì nhón, nặng hơn thì nắm. Có thể ép kiểu bằng dòng lệnh.")
    d.fig("d_decision.png", "Chọn kiểu cầm từ bề rộng và khối lượng của vật.", width=6.4)
    d.code("python run_demo_grasp.py --object cup_small            # tự chọn\n"
           "python run_demo_grasp.py --object cup_small --hold     # ép nắm\n"
           "python run_demo_grasp.py --object cup_small --pinch    # ép nhón")
    d.src("run_demo_grasp.py · choose_mode, kind_order; demo_grasp.py · WRAP_D_MIN/MAX, PINCH_D_MAX, "
          "PINCH_MASS_MAX.")

    # ----------------------------------------------------------------------- 6
    d.h2("6. Chọn độ cao cầm: từ giữa vật, nới dần")
    d.bullets([
        "Bắt đầu ở **giữa chiều cao vật** (h = 0,5; lệch tới 0,07 vẫn tính là giữa, vì đầu ngón luôn chạm cao hơn tâm "
        "cầm một chút).",
        "Mỗi lượt mô phỏng **3 tư thế tay khác nhau**. Nếu **2 lượt liền** không có cách nào đạt thì nới ra một mức: "
        "thử thêm h = 0,4 và 0,6; lại hỏng thì 0,3 và 0,7; cứ thế. Hết các mức thì chuyển sang kiểu cầm kế tiếp.",
        "Có một cách cầm đạt thì dừng tìm: chỉ thử thêm **2 tư thế tay khác ở cùng chỗ cầm** rồi so 3 tư thế đó.",
    ])
    d.fig("d_bands.png", "Trái: các mức độ cao trên thân vật. Phải: thứ tự thử; mũi tên đỏ là khi hỏng 2 lượt liền.",
          width=6.4)
    d.src("run_demo_grasp.py · band_heights, band_of, search_band, more_poses.")

    # ----------------------------------------------------------------------- 7
    d.h2("7. Sinh tư thế tay")
    d.p("Ở mỗi mức độ cao, planner liệt kê vài nghìn tư thế bàn tay đặt sẵn quanh vật (chưa khép ngón):")
    d.bullets([
        "**Nắm:** đặt lòng bàn tay áp sát thân vật, rồi thay đổi: đứng ở phía nào của vật (cứ 30° một vị trí); bàn tay "
        "dựng đứng, nghiêng 30°, 60° hay úp hẳn xuống; xoay bàn tay quanh lòng bàn tay để ngón chỉ ngang hay chéo; "
        "và xê dịch vài cm lên xuống, sang trái phải.",
        "**Nhón:** đặt đầu ngón cái và đầu ngón trỏ (+ giữa) ở hai bên vật, mở rộng hơn bề rộng vật 6–16 mm, rồi cũng "
        "thay đổi hướng bàn tay như trên.",
        "Tư thế vi phạm luật tay phải (mục 4) bị bỏ ngay.",
    ])
    d.fig("r_grid.png", "Trái: các tư thế nắm quanh cup_small ở giữa vật; mỗi mũi tên là hướng lòng bàn tay áp vào. "
          "Đỏ: tay phải đi vào từ bên trái → bỏ. Phải: một tư thế trong số đó.")
    d.src("demo_grasp.py · sample_wrist_poses, sample_pinch_axis, sample_pinch_specs, wrist_ok; "
          "run_demo_grasp.py · wrap_grid, pinch_candidates.")

    # ----------------------------------------------------------------------- 8
    d.h2("8. Loại nhanh các tư thế hỏng")
    d.p("Kiểm tra chính xác trong MuJoCo (mục 9) tốn khoảng 0,1 s cho mỗi tư thế, nên trước đó có một bước loại rẻ. "
        "Mỗi khối va chạm của tay được rải khoảng 60 điểm. Planner dùng torch tính vị trí các điểm này cho hàng nghìn "
        "tư thế cùng một lúc, rồi tra SDF (mục 3) xem mỗi điểm cách vật bao xa. Một tư thế bị loại nếu:")
    d.numbers([
        "tay đang mở đã cắm vào vật,",
        "tay chạm hoặc sát mặt bàn,",
        "khép hết các ngón mà ngón cái hoặc ngón trỏ vẫn không với tới vật.",
    ])
    d.p("Tư thế chỉ \"suýt\" vi phạm thì vẫn giữ lại, xếp sau, để bước kiểm tra chính xác quyết định.")
    d.fig("r_prescreen2.png", "Bốn tư thế, số đo là của chính bước loại nhanh. Tư thế 2–4 là tư thế 1 bị dịch đi "
          "để minh hoạ từng kiểu bị loại.")
    d.key("**Vì sao tin được bản torch:** torch tính vị trí tay từ đúng file mô hình mà MuJoCo dùng. Lệnh "
          "`run_grasp_opt.py --check-fk` cho thấy hai bên lệch nhau khoảng 1e-15. Cách tính vị trí tay bằng torch theo "
          "lô là ý tưởng lấy từ dex-retargeting.")
    d.src("demo_grasp.py · prescreen, HullHand; grasp_optimizer.py · TorchHand; run_demo_grasp.py · soft_select.")

    # ----------------------------------------------------------------------- 9
    d.h2("9. Kiểm tra trong MuJoCo và tìm điểm chạm")
    d.key("**Điểm chạm được tính bằng MuJoCo, nhưng chỉ dùng phần dò va chạm hình học, không chạy vật lý.** Planner "
          "tự đặt góc từng khớp rồi hỏi MuJoCo: \"ngón này còn cách vật bao xa, ở điểm nào?\". Không có lực, không có "
          "thời gian, vật không bị đẩy đi.")
    d.fig("d_two_uses.png", "Hai cách dùng MuJoCo trong dự án: làm máy tính hình học (mục này) và làm máy mô phỏng "
          "vật lý (mục 12).", width=6.4)
    d.p("Với mỗi tư thế tay còn lại sau bước 8:")
    d.numbers([
        "Đặt tay vào tư thế đó, ngón còn mở. Bật chế độ để MuJoCo báo khoảng cách từ tay tới vật khi còn cách ≤ 12 mm.",
        "Xoay ngón cái vào cho nó đứng đối diện các ngón kia: thử 4 góc xoay, lấy góc xoay vào nhiều nhất mà ngón cái "
        "chưa chạm vật. Góc nào ngón cái cũng lún vào vật thì loại tư thế.",
        "Khép **từng ngón một mình**: mỗi bước tăng góc motor 0,04 rad và hỏi MuJoCo khoảng cách ngón ↔ vật.",
        "Khi còn ≤ 0,5 mm thì chia đôi khoảng góc 8 lần để có góc chạm chính xác. **Điểm chạm** chính là điểm gần nhất "
        "MuJoCo trả về ở góc đó, lưu lại cả trên vật và trên ngón.",
        "Kiểm tra luật: kiểu nắm thì lòng bàn tay phải áp vật (≤ 3 mm); ngón khép không được sát bàn dưới 6 mm.",
        "Chọn độ mở tay khi đưa vào: mỗi ngón mở bớt so với góc chạm, lấy độ mở nhỏ nhất mà không quệt vật.",
    ])
    d.p("**\"Ngón cái đối diện\"** nghĩa là ngón cái ép vào vật từ phía ngược lại với các ngón kia, như hai má của cái "
        "kẹp hay bàn tay LEGO. Sau khi có điểm chạm, planner đo góc giữa hướng ép của ngón cái và hướng ép trung bình "
        "của các ngón kia: 180° là đối diện hoàn toàn, cần ≥ 150°. Lý do: xem Phần B, mục 3.")
    d.fig("r_sweep_pinch.gif", "Hàng loạt tư thế nhón 3 ngón trên cup_small. Ngón khép dần, chữ dưới cùng là khoảng "
          "cách MuJoCo đo được; lúc chạm hiện chấm xanh (trên vật) và chấm vàng (trên ngón). Chữ đỏ là tư thế bị loại, "
          "quầng đỏ đánh dấu chỗ tay lún vào vật.", width=5.4, strip="r_sweep_pinch_strip.png", strip_width=6.4,
          key="sweep_pinch")
    d.fig("r_sweep_wrap.gif", "Tương tự với kiểu nắm: lòng bàn tay áp vào trước, rồi ngón cái và các ngón khép lần "
          "lượt. Tư thế #2 bị loại vì khi xoay ngón cái vào để đối diện các ngón, ở cả 4 góc thử nó đều lún vào cốc.",
          width=5.4, strip="r_sweep_wrap_strip.png", strip_width=6.4, key="sweep_wrap")
    d.p("Vì dùng đúng lớp va chạm mà mô phỏng dùng, điểm chạm tính ở đây khớp với điểm chạm thật trong mô phỏng tới "
        "**1–2 mm** ({fig:contacts}).")
    d.src("demo_grasp.py · Evaluator.evaluate, Evaluator._finish, sweep_close, sweep_actuator, make_check_model, "
          "_dists, choose_preshape, OPPOSED_MIN_DEG. MuJoCo docs: Computation › Collision detection (geom margin).")

    # ----------------------------------------------------------------------- 10
    d.h2("10. Tính lực bóp")
    d.p("Khi một ngón chạm vật, motor của ngón đó chuyển sang chế độ **bóp với lực không đổi**: nó đẩy ngón vào vật "
        "với một mô-men (lực xoắn ở khớp) đặt trước, và giữ nguyên mức đó suốt lúc nhấc, xoay và mang, không tự tăng "
        "giảm theo từng lúc. Tay Inspire thật cũng điều khiển theo kiểu đặt ngưỡng lực như vậy. Mỗi motor có mức riêng, "
        "ví dụ ngón cái có thể bóp mạnh hơn ngón giữa.")
    d.p("Câu hỏi là chọn mức bóp cho từng motor thế nào để vật không trượt dù trọng lực kéo theo hướng nào trong lúc "
        "xoay 360°. Planner giải một bài **tối ưu tuyến tính (LP)**: tìm các con số (mô-men từng motor, lực ở từng điểm "
        "chạm) thoả cùng lúc:")
    d.bullets([
        "**cân bằng lực:** các lực tiếp xúc giữ được vật trước trọng lực, khi nhấc, khi mang, và khi vật đã bị xoay "
        "45°, 90°, …, 315° quanh cổ tay (tổng 14 trường hợp);",
        "**không trượt:** mỗi lực nằm trong \"nón ma sát\": lực trượt ngang không lớn hơn hệ số ma sát × lực ép;",
        "**đúng motor:** lực ở mỗi ngón khớp với mô-men motor của ngón đó, và mô-men không vượt giới hạn motor.",
    ])
    d.p("Để có dư, ma sát dùng khi tính được hạ 30% và tải nhân 1,5. Planner chọn cách chia lực bóp chịu được tải lớn "
        "nhất, rồi bóp đủ để giữ được gấp 3 lần trọng lượng (nếu motor cho phép).")
    d.fig("r_force.png", "Trái: điểm chạm của một lần nhón cup_small nhìn từ trên; mũi tên là lực ép, nêm là nón ma "
          "sát. Phải: hướng trọng lực nhìn từ bàn tay trong lúc xoay 360°; một bộ lực bóp phải giữ được ở mọi hướng.")
    d.src("demo_grasp.py · force_lp, contact_jacobians, SQUEEZE_SAFETY. Nón ma sát tuyến tính hoá: Murray, Li, "
          "Sastry, A Mathematical Introduction to Robotic Manipulation (1994), ch. 5. Bộ giải HiGHS qua "
          "scipy.optimize.linprog.")

    # ----------------------------------------------------------------------- 11
    d.h2("11. Tìm đường tiếp cận")
    d.p("Có tư thế cầm rồi, planner tìm đường đưa tay từ ngoài vào tới tư thế đó mà không quệt vật, không sát bàn. "
        "Cách chọn:")
    d.numbers([
        "**Hình dạng đường đi:** một đoạn tự do dài 10 cm, rồi 3 cm cuối đẩy thẳng vào chỗ cầm. Suốt đường, các ngón "
        "giữ độ mở chọn ở mục 9.",
        "**Hướng đẩy 3 cm cuối:** thử 7 hướng: theo pháp tuyến lòng bàn tay, chéo về phía đầu ngón, dọc ngón, ngược "
        "ngón, từ phía ngón cái, từ phía ngón út, thẳng từ trên xuống. Bỏ hướng nào bắt tay đi từ trái sang.",
        "**Hướng xuất phát của đoạn 10 cm:** khoảng 24 hướng ở bên phải, trước, sau và phía trên ({fig:r_scene.png}).",
        "**Quét nhanh:** với mỗi tổ hợp, torch đặt tay ở 28 điểm dọc đường và đo khoảng cách tới vật và bàn. Bỏ đường "
        "nào tay cách vật < 2 mm hoặc cách bàn < 6 mm.",
        "**Xếp hạng:** ưu tiên đường thẳng nhất (đoạn tự do cùng hướng với đoạn đẩy vào), khoảng hở rộng nhất, và đẩy "
        "theo pháp tuyến lòng bàn tay.",
        "**Kiểm tra lại trong MuJoCo:** 6 đường tốt nhất được đo lại ở 32 điểm bằng hình học chính xác; đường đầu tiên "
        "đạt thì dùng. Không đường nào đạt thì loại tư thế cầm (\"không có đường đưa tay vào\"): tư thế cầm vẫn đúng, "
        "chỉ là không có cách đưa tay tới đó.",
    ])
    d.fig("r_approach2.png", "Các đường đã thử cho tư thế cầm cup_small được chọn: đỏ là đường bị bỏ, trắng là đường "
          "hợp lệ, xanh lá rồi cam là đường được chọn.", width=6.0)
    d.fig("r_approach.gif", "Tay đi theo đường được chọn, chữ dưới cùng là khoảng cách MuJoCo đo được tới vật và bàn.",
          width=4.8, strip="r_approach_strip.png", strip_width=6.4)
    d.src("demo_grasp.py · plan_approach, approach_dirs, verify_approach.")

    # ----------------------------------------------------------------------- 12
    d.h2("12. Mô phỏng kiểm chứng: 9 lần mỗi tư thế")
    d.p("Đây là lúc dùng MuJoCo **có vật lý** (bước 2 ms, khoảng 9 s mỗi lần). Các ngón khép đồng bộ; ngón nào chạm vật "
        "thì chuyển sang bóp với lực ở mục 10. Mỗi tư thế được chạy 9 lần:")
    d.table("9 lần chạy của một tư thế.", ["Lần", "Khác gì so với kế hoạch"], [
        ["1 (chuẩn)", "Đúng như kế hoạch"],
        ["2 – 9 (có nhiễu)", "Mỗi lần ngẫu nhiên khác nhau: vật lệch chỗ ±3 mm và xoay lệch ±3° (giống camera đo sai); "
                             "vật trơn hơn (ma sát còn 70–100%); vật nặng hơn 0–20%"],
    ], [1.3, 5.0])
    d.fig("d_timeline.png", "Kịch bản một lần chạy và các thời điểm đo.")
    d.fig("r_task_cup_small.gif", "Một lần chạy đầy đủ với cup_small: nhón 3 ngón, nhấc 20 cm, xoay 360°, mang sang B "
          "và đặt xuống.", width=5.0, strip="r_task_cup_small_strip.png", strip_width=6.0)
    d.fig("r_task_cup_small_contacts.png", "Điểm chạm kế hoạch và thực tế. Hàng trên: điểm tính ở mục 9 (xanh trên "
          "vật, vàng trên ngón). Hàng dưới: sau khi bóp, chấm đỏ là điểm chạm thật trong mô phỏng; lệch 1–2 mm.",
          width=6.0, key="contacts")
    d.src("scene.py · run_task; run_demo_grasp.py · simulate, render_plan.")

    # ----------------------------------------------------------------------- 13
    d.h2("13. Chấm điểm và kết quả")
    d.table("Một lần chạy được tính là thành công khi đủ các điều kiện sau.", ["Đo", "Ngưỡng"], [
        ["Vật còn trong tay sau khi nhấc, xoay, mang", "trượt < 20 mm và < 15°"],
        ["Đặt xuống B", "lệch < 20 mm, nghiêng < 10°"],
        ["Tay so với bàn, suốt nhiệm vụ", "cách ≥ 5 mm, không đè bàn"],
    ], [3.2, 2.6])
    d.p("Một tư thế **đạt** khi thành công ≥ 8/9 lần, đúng mọi luật và có ngón cái đối diện. Trong các tư thế đạt, cái "
        "nào ít đẩy vật, ít trượt, điểm chạm thật sát kế hoạch hơn thì xếp trên.")
    d.p("Kết quả nằm trong `results_<vật>/`: `plans.json` (các tư thế, xếp hạng), GIF và ảnh điểm chạm (với `--gif`). "
        "Cuối mỗi lần chạy, MuJoCo viewer mở và chiếu lần lượt 3 tư thế tốt nhất; xem lại sau bằng `--replay`.")
    d.code("cd grasp_opt\n"
           "python run_demo_grasp.py --object cup_small --gif        # lập kế hoạch, lưu GIF, mở viewer\n"
           "python run_demo_grasp.py --object cup_small --replay 0   # xem lại tư thế #0 trong viewer")
    d.src("run_demo_grasp.py · summarize, accepted, rank_key, view, main.")

    # ----------------------------------------------------------------------- 14
    d.h2("14. Đọc log: một lần chạy thật từ đầu đến cuối")
    d.p("Ví dụ cup_small_tall (Ø60 × 150 mm, 0,2 kg). Log dưới đây đã rút gọn; chú thích sau dấu ← là của báo cáo.")
    d.code("kiểu cầm chính: NHÓN — vừa cả hai; 0,20 kg ≤ 0,40 kg → nhón       ← mục 5\n"
           "thứ tự thử: NHÓN 3 NGÓN → NẮM → NHÓN 2 NGÓN\n"
           "══ NHÓN 3 NGÓN · mức độ cao 0: tâm cầm ở h = 0.5 ══                  ← mục 6\n"
           "   lưới 2412 → lọc nhanh: đạt 666, gần đạt 742 → kiểm tra 240       ← mục 7, 8\n"
           "   đã kiểm tra 240/240 → đạt 179, loại 61                            ← mục 9–11\n"
           "   lý do loại nhiều nhất: 39 × tay mở cắm vào vật; 22 × ngón cái không chạm\n"
           "══ Mô phỏng lượt 1/2: 3 tư thế tay × 9 lần ══                         ← mục 12\n"
           "   pinch3 h=0.50  cái đối 166°  chắc 5/9  (6 × trượt, 15 × rơi)\n"
           "   pinch3 h=0.51  cái đối 165°  chắc 1/9\n"
           "   pinch3 h=0.51  cái đối 170°  chắc 0/9\n"
           "   lượt 1 chưa có cách nào đạt → thử lượt sau                        ← 3 tư thế khác\n"
           "══ Mô phỏng lượt 2/2 ══   1/9, 0/9, 0/9\n"
           "   mức 0: 2 lượt không đạt → nới ra khỏi giữa: mức 1 (h = 0.4, 0.6)\n"
           "   ... mức 1: lượt 1 = 4/9, 1/9, 1/9;  lượt 2 = 3/9, 3/9, 0/9  → nới ra mức 2\n"
           "══ NHÓN 3 NGÓN · mức độ cao 2: tâm cầm ở h = 0.3, 0.7 ══\n"
           "   lượt 1 = 2/9, 0/9, 0/9\n"
           "   lượt 2:  pinch3 h=0.74  cái đối 177°  chắc 9/9  trượt khi xoay 14.8 mm   ← ĐẠT\n"
           "✓ Đạt → chỉ thử thêm tư thế tay khác ở chỗ này rồi dừng\n"
           "══ thử thêm 2 tư thế tay khác ở cùng chỗ cầm (h ≈ 0.74) ══   4/9, 0/9\n"
           "TỔNG THỜI GIAN LẬP KẾ HOẠCH  77.9 s")
    d.fig("d_runlog.png", "Cùng lần chạy đó: mỗi cột là một tư thế tay (9 lần mô phỏng). Hỏng 2 lượt ở giữa vật → nới ra "
          "mức 1 → lại hỏng → nới ra mức 2 → có tư thế 9/9 thì dừng và thử thêm 2 tư thế cùng chỗ.")
    d.table("Planner quyết định gì sau mỗi lượt.", ["Lượt", "Thử gì", "Kết quả", "Quyết định"], [
        ["1", "mức 0 (giữa), 3 tư thế nhón 3 ngón", "5/9, 1/9, 0/9 — chủ yếu rơi khi nhấc/xoay", "thử lượt sau"],
        ["2", "mức 0, 3 tư thế khác", "1/9, 0/9, 0/9", "hỏng 2 lượt → nới ra mức 1"],
        ["3–4", "mức 1 (h 0,4 / 0,6)", "cao nhất 4/9", "hỏng 2 lượt → nới ra mức 2"],
        ["5", "mức 2 (h 0,3 / 0,7)", "2/9, 0/9, 0/9", "thử lượt sau"],
        ["6", "mức 2, 3 tư thế khác", "9/9 ở h = 0,74, nghiêng 48° từ trên xuống", "ĐẠT → dừng tìm"],
        ["thêm", "2 tư thế khác cùng chỗ cầm", "4/9, 0/9", "báo cáo 3 tư thế, chọn cái 9/9"],
    ], [0.6, 2.0, 2.4, 1.6])

    # ======================================================================= PHẦN B
    d.part("PHẦN B. KẾT QUẢ VÀ HIỆN TRẠNG")

    # ----------------------------------------------------------------------- B1
    d.h2("1. Kết quả trên cup_small và rubik")
    d.table("Kết quả với code hiện tại (mỗi tư thế chạy 9 lần, có xoay 360°).",
            ["Vật", "Kích thước, khối lượng", "Kiểu được chọn", "Chỗ cầm", "Ngón cái", "Giữ", "Thời gian"], [
                ["cup_small", "Ø60 × 100 mm, 0,20 kg", "nhón 3 ngón", "h = 0,55", "180°", "9/9", "25 s"],
                ["rubik", "70 × 70 × 70 mm, 0,12 kg", "nhón 3 ngón", "h = 0,53", "180°", "9/9", "16 s"],
            ], [1.0, 1.6, 1.1, 0.8, 0.7, 0.5, 0.8])
    d.table("Ba tư thế tay ở cùng chỗ cầm của cup_small.", ["Tư thế", "Ngón cái", "Giữ", "Trượt khi xoay",
                                                             "Cổ tay"], [
        ["A (được chọn)", "180°", "9/9", "10 mm", "nghiêng 44°, vào từ trên xuống"],
        ["B", "166°", "6/9", "16 mm", "nghiêng −6°, vào từ trên xuống"],
        ["C", "170°", "2/9", "rơi", "nghiêng 26°, vào từ trên xuống"],
    ], [1.2, 0.9, 0.6, 1.1, 2.6])
    d.fig("r_task_rubik.gif", "rubik: nhón 3 ngón, ngón cái đối 180°, giữ 9/9.", width=5.0,
          strip="r_task_rubik_strip.png", strip_width=6.0)
    d.p("Cả hai vật nặng dưới 0,4 kg và vừa cả nắm lẫn nhón, nên planner chọn nhón. Với `--hold`, cup_small cho ra kiểu "
        "nắm nghiêng 30° (giống cầm cốc uống nước), ngón cái đối 167–169°, cũng giữ 9/9.")

    # ----------------------------------------------------------------------- B2
    d.h2("2. Cầm ngang hẳn: cup_small_tall")
    d.p("Câu hỏi: vì sao planner hầu như chọn tay đi chéo từ trên xuống, mà không cầm ngang như cầm cốc uống nước? "
        "cup_small_tall (Ø60 × 150 mm, 0,2 kg) được tạo để thử, cùng một thí nghiệm riêng: chỉ lấy các tư thế nhón "
        "ngang (lòng bàn tay dựng đứng, ngón nằm ngang) ở giữa vật.")
    d.table("Nhón ngang ở giữa vật (h = 0,5), nhón 3 ngón.", ["", "cup_small (100 mm)", "cup_small_tall (150 mm)"], [
        ["Tư thế ngang, đúng luật tay phải", "750", "750"],
        ["Tay mở cách bàn < 6 mm", "397 (53%)", "188 (25%)"],
        ["Qua kiểm tra chính xác (trong 400 đầu)", "64", "80"],
        ["Mô phỏng có xoay 360° (3 tư thế tốt nhất)", "1 – 5 / 9", "1 – 5 / 9"],
    ], [2.6, 1.6, 1.8])
    d.fig("r_horizontal.png", "Trái: nhón ngang với ngón cái ở trên trên cup_small, tay ngập dưới mặt bàn. Giữa: nhón "
          "ngang trên cup_small_tall, qua mọi kiểm tra nhưng chỉ giữ 5/9 khi xoay. Phải: cách planner chọn.")
    d.bullets([
        "**Bàn là một phần nguyên nhân:** khi ngón cái ở trên, ngón áp út, ngón út và khối lòng bàn tay treo thấp hơn "
        "điểm nhón khoảng 62 mm. Vật cao hơn thì ít tư thế chạm bàn hơn (53% xuống 25%). Planner cũng có thể lật tay "
        "cho ngón út lên trên, nên ngay cả cốc 100 mm vẫn có tư thế ngang không chạm bàn.",
        "**Lý do chính là phép thử xoay 360°:** nhón ngang chỉ giữ được tối đa 5/9 (trượt 15–29 mm), còn nhón nghiêng "
        "44–48° từ trên xuống giữ 9/9. Với cup_small_tall, planner chọn nhón nghiêng 48° ở h = 0,74.",
        "**Nắm ngang hẳn** thì vướng hình học tay: khi lòng bàn tay áp vào thân cốc, ngón cái xoay vào để đối diện "
        "sẽ quét ngay trước lòng bàn tay và lún vào cốc ({fig:sweep_wrap}, tư thế #2). Nghiêng lòng bàn tay khoảng "
        "30° thì nắm được.",
    ])
    d.fig("r_task_cup_small_tall.gif", "cup_small_tall: nhón nghiêng 48° từ trên xuống ở h = 0,74, giữ 9/9.",
          width=5.0, strip="r_task_cup_small_tall_strip.png", strip_width=6.0)

    # ----------------------------------------------------------------------- B3
    d.h2("3. Vì sao ngón cái phải đối diện")
    d.fig("d_opposition.png", "Lực bóp nhìn từ trên. Trái: ngón cái lệch, phải dựa vào ma sát để cân. Phải: ngón cái "
          "đối diện, lực triệt tiêu theo pháp tuyến.", width=6.4)
    d.p("Bằng chứng từ mô phỏng: ở các tư thế nắm có ngón cái chỉ đối 100–127°, đo lực ngay lúc vật trượt thấy tỉ số "
        "lực ma sát / lực ép ở các ngón đạt 0,69–0,70, bằng đúng hệ số ma sát. Tổng lực bóp khoảng 35 N trong khi vật "
        "chỉ nặng 2 N, và bóp mạnh gấp 3 cũng không đỡ: vật bị \"bóp trượt ra\". Các tư thế có ngón cái đối 166–180° "
        "thì giữ được tới 9/9. Vì vậy planner luôn ưu tiên ngón cái đối diện.")

    # ----------------------------------------------------------------------- B4
    d.h2("4. Các luật và thông số hiện tại")
    d.table("Các con số planner đang dùng.", ["Nhóm", "Thông số", "Giá trị", "Ở đâu"], [
        ["An toàn", "Tay cách bàn (lập kế hoạch / mô phỏng)", "≥ 6 / ≥ 5 mm", "demo_grasp.TABLE_CLEAR, scene"],
        ["Tay phải", "Không đi từ trái; lòng bàn tay không ngửa; cổ tay không chúc xuống bàn", "luôn bật",
         "demo_grasp.wrist_ok"],
        ["Kiểu cầm", "Nắm / nhón / chuyển theo khối lượng", "20–75 mm / ≤ 100 mm / 0,4 kg", "demo_grasp"],
        ["Ngón cái", "Coi là đối diện khi", "≥ 150°", "OPPOSED_MIN_DEG"],
        ["Ma sát", "Mọi vật / đầu ngón cao su", "0,7 / 0,9", "scene.MU_OBJ, MU_FINGER"],
        ["Lực", "Bóp đủ giữ; mô-men tối đa mỗi motor", "3 lần trọng lượng; 0,8 N·m", "force_lp"],
        ["Tìm", "Tư thế mỗi lượt; lượt hỏng liền thì nới; tư thế kết quả", "3; 2; 3", "run_demo_grasp"],
        ["Chấp nhận", "Số lần thành công", "≥ 8/9", "ACCEPT_RATE"],
        ["Nhiệm vụ", "Nhấc; xoay quanh cổ tay; mang sang", "20 cm; 360°; 20 cm", "scene.LIFT2, ROT_DEG"],
    ], [0.9, 2.6, 1.5, 1.7])

    # ----------------------------------------------------------------------- B5
    d.h2("5. Liên hệ với dex-retargeting")
    d.table("Phần nào lấy từ dex-retargeting.", ["Thành phần", "Trạng thái"], [
        ["Hệ trục tay (x pháp tuyến lòng bàn tay, y phía ngón cái, z dọc ngón)", "Dùng chung"],
        ["Tính vị trí tay bằng torch, theo lô, từ đúng mô hình tay", "Dùng (loại nhanh, tìm đường tiếp cận)"],
        ["Đạo hàm tự động (autograd) của torch", "Dùng (tính lực bóp)"],
        ["Bộ tối ưu gradient kiểu dex (grasp_optimizer.py, DemoCost)", "Còn trong code, không dùng trong "
                                                                       "run_demo_grasp.py"],
    ], [4.0, 2.4])
    d.p("Bộ tối ưu gradient không được dùng vì bài toán cầm có rất nhiều nghiệm \"tạm được\" (cực tiểu địa phương), "
        "và SDF chỉ là xấp xỉ. Cách phễu dựa thẳng trên hình học và vật lý của MuJoCo, nên kết quả khớp với mô phỏng "
        "hơn.")

    # ----------------------------------------------------------------------- B6
    d.h2("6. Giới hạn và việc tiếp theo")
    d.table("Những gì chưa làm được.", ["Giới hạn", "Ảnh hưởng"], [
        ["Bài toán lực bi quan với kiểu nhón (coi đầu ngón là một điểm)", "Nhón luôn bị gắn cảnh báo; phải kiểm tra "
                                                                            "hết ứng viên nên chậm hơn"],
        ["Kết quả chênh giữa các lần chạy", "Mỗi lượt chỉ mô phỏng 3 tư thế, nên còn phụ thuộc may rủi"],
        ["Vẫn trượt 7–15 mm khi xoay 360°", "Tiếp xúc mềm của MuJoCo; chưa so với tay thật"],
        ["Chưa có cánh tay robot", "Chưa biết cánh tay có với tới tư thế cổ tay đã chọn không"],
        ["Chỉ một vật trên bàn", "Chưa xét các vật xung quanh (ví dụ rổ pin)"],
        ["Ma sát, lực bóp là giả định", "Cần đo trên tay thật"],
    ], [3.0, 3.6])
    d.warn("**Chưa nên chạy trên tay thật ngay.** Trước đó cần: đo ma sát và lực bóp thật của tay Inspire; thêm cánh "
           "tay robot; thêm vật xung quanh vào cảnh; sửa bài toán lực cho kiểu nhón.")
