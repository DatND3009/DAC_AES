# Maze custom v3 refine

6 runs DAC thường, steady, seeds 42–47; `maze_431`–`maze_436`.
150.000 steps/run, 6 notebook sessions, mỗi session một seed.
Alpha = 0.5, beta = 1, reward/beta như DAC cố định.

Giữ setting v3 hai target: (75,25), (25,75), reward +1 khi vào target,
kết thúc episode rồi reset về (0.5,0.5). Cửa tĩnh, không timeout episode.
Không thêm reward exploration hoặc phạt collision.

## Action sau xử lý

Một processor dùng chung xử lý action lúc warm-up, lúc tương tác và lúc
actor lấy mẫu trong update. Action được xử lý trước khi đưa vào environment.
Environment kiểm tra đường đi rồi thực hiện đúng displacement đó; không chạy
thêm một lần chiếu va chạm của GridMap lên action đã xử lý.

Các thành phần sau dùng action sau xử lý:

- Replay, Q1/Q2 và các Q target liên quan.
- Ratio network cho cả policy sample và replay sample.
- Actor loss, value target, policy entropy và mixture entropy.
- Log-prob của cả policy sample mới và action lấy từ replay.

Tọa độ và action được giữ float64 trong geometry, environment và replay.
Neural networks vẫn tính float32. Các protocol cũ giữ replay float32 và core
chuyển động cũ.

## Cách lùi và mật độ xác suất

Action không va chạm giữ nguyên. Với action va chạm, giữ hướng và đưa endpoint
về dải rộng tối đa **0.01 ô trước điểm chạm**. Khoảng lùi thay đổi theo độ dài
action ban đầu để không dồn toàn bộ xác suất vào đúng một mặt tường.

Gọi r là độ dài action, D là khoảng cách tới va chạm đầu tiên theo hướng đó,
R là độ dài lớn nhất trong miền action [-1,1]² theo cùng hướng, và
w = min(0.01, D/2). Processor dùng:

```
r_out = r                                  nếu r <= D
r_out = D - w * (r - D) / (R - D)          nếu r > D
```

Nhánh va chạm gập phần đuôi vào dải [D-w,D], không đổi hướng. Vì vậy một
action cuối cùng có thể có hai tiền ảnh: một action vốn hợp lệ và một action
đã được gập lại. Mật độ cuối cùng là tổng mật độ từ hai nhánh, có hệ số
Jacobian đổi biến. Không lấy Gaussian.log_prob tại action đã sửa để thay cho
mật độ sau xử lý. Phép gập liên tục, có đạo hàm trên từng nhánh; actor vẫn
dùng reparameterization gradient của DAC qua action sau xử lý.

Trong tính toán số, điểm sát đúng mặt tường được lùi một guard 1e-10 ô;
atanh dùng miền mở với guard 1e-12. Đây là giới hạn số của công thức trên.

## Chạy và theo dõi

```sh
python train.py --config-name custom_v3_refine seed=42 wandb_cfg.run_name=maze_431
```

Notebook `kaggle/dac-aes.ipynb` có 6 sessions tương ứng seeds 42–47.
Chỉ session 1 được bật ban đầu. Giữ nguyên các cell setup và credentials.

- Manifest: `experiments/maze_custom_v3_refine.json`.
- W&B group: `maze_custom_v3_refine_steady`.
- Outputs: `results/maze_custom_v3_refine/steady/dac/seed_<seed>/`.
- Sheet: `Maze custom v3 refine` trong workbook quản lý thực nghiệm.

Log bổ sung: `train/processed_action_norm`, `train/actual_displacement_norm`,
`train/max_action_execution_error`. Training dừng nếu displacement thực khác
action sau xử lý quá 1e-8, để tránh âm thầm lưu một action khác hành động đã chạy.

Đây là protocol riêng revision 1; không ghi đè runs hoặc cache v3 revision 2.
