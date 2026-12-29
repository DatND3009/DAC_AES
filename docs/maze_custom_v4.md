# Maze custom v4

40 runs: SAC v2 và DAC thường, hai mode `steady` / `drift_fixed`, 10 seed 42–51.
Mỗi run 150.000 bước. DAC cố định alpha=0.5, beta=1; SAC v2 tự học temperature.
Hai mô hình tiếp tục dùng SAlpha phiên bản số học 7 của v3 refine.

- Start `(0.5, 0.5)`. Target ẩn tại ô `(75, 25)` và `(25, 75)`, cố định suốt run.
- Đi từ ô khác vào target nhận +1, kết thúc episode và reset về start. Không giới hạn độ dài episode.
- Bốn cửa rộng 6 ô. Layout đầu có khoảng mở `[17,23)` và `[77,83)` trên cả hai trục.
- Mỗi đoạn vách có sáu vị trí cửa. Đầu cửa phía dưới/trái: 3, 10, 17, 24, 31, 38; phía trên/phải cộng 53.
- `steady` giữ layout đầu. `drift_fixed` đổi vị trí cả bốn cửa sau mỗi khoảng 400–800 bước, lấy mẫu số nguyên đều.
- Từng cửa nhảy ít nhất 14 ô và không dùng lại ba vị trí gần nhất. Vị trí bốn cửa được lấy mẫu độc lập.
- Nếu agent đang ở khe cửa thì hoãn cả lần đổi đến khi agent ra khỏi khe. Agent không bị đẩy hay teleport khi đổi cửa.
- Khoảng 400–800 bước tiếp theo tính từ lần đổi thực tế, không dồn nhiều lần đổi sau khi hoãn.
- Seed quyết định chuỗi khoảng chờ và layout, độc lập với RNG của actor/replay. Cùng seed dùng cùng chuỗi; thời điểm thực tế có thể khác vì hoãn trong khe.
- Observation chỉ gồm tọa độ tuyệt đối. `prepare_step` áp dụng drift trước khi lấy mẫu/refine action. Replay giữ action đã xử lý và phase geometry lúc thu thập.

Notebook có 8 session, mỗi session 5 runs. Hai session liên tiếp đủ 10 seed của một model/mode.
Danh sách run `maze_521`–`maze_560` nằm trong `experiments/maze_custom_v4.json`.

`events.jsonl` ghi đổi cửa, thời điểm dự kiến/thực tế, số bước hoãn và sự kiện qua phòng.
Sự kiện qua phòng ghi số vị trí ô dọc vách đã ghé trong dải cách vách tối đa khoảng 5 ô, tính từ lần drift, reset hoặc lần qua cùng hướng trước đó.
`coverage.jsonl` và thống kê phase dùng thời điểm đổi thực tế.
`visited_cells.npy` lưu ô sau action ở từng bước để dựng lại heatmap. Snapshot chỉ lưu tại các mốc cấu hình, không lưu thêm một snapshot sau mỗi lần drift.
