# Maze custom v3 refine

90 runs = 5 model × 3 mode × 6 seeds (42–47), 150.000 steps/run.
Toàn bộ `maze_431`–`maze_520` chia thành 15 notebook sessions,
mỗi session 6 seeds của một model/mode, chạy tuần tự và dừng nếu một run lỗi.

Các model: SAC v2, DAC, DAC dynamic beta, DAC dynamic alpha,
DAC dynamic alpha+beta. DAC cố định alpha = 0.5, beta = 1, reward/beta.
Dynamic beta giữ alpha = 0.5; dynamic alpha giữ beta = 1.
Dynamic alpha+beta học cả hai; SAC dùng automatic temperature.

Giữ setting v3 hai target: (75,25), (25,75), reward +1 khi vào target,
kết thúc episode rồi reset về (0.5,0.5). Không timeout episode.
Không thêm reward exploration hoặc phạt collision.

- `steady`: target cố định toàn run, cửa tĩnh.
- `drift_random`: cửa abrupt tại 30k/60k/90k/120k; random lại cả hai
  target mỗi lần ăn reward rồi reset. Target giữ nguyên giữa hai lần reset.
- `drift_fixed`: cùng cơ chế cửa abrupt; target cố định toàn run.

Mỗi lần drift, bốn cửa lấy mẫu độc lập theo lịch seed như custom v3,
rộng 10 ô, nhảy 15–32 ô. Giữ cách đưa vị trí về ô trống gần nhất nếu
cửa đóng trùm lên agent, như v3 hiện tại. Cập nhật layout và vị trí trước
khi policy lấy mẫu để displacement được thực hiện đúng bằng action đã xử lý.

## Action sau xử lý

Một processor dùng chung xử lý action lúc warm-up, lúc tương tác và lúc
actor lấy mẫu trong update. Action được xử lý trước khi đưa vào environment.
Environment thực hiện trực tiếp displacement đó; không chạy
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
mật độ sau xử lý. Khi vị trí nằm trong vùng trống và D > 0, phép gập liên tục,
có đạo hàm trên từng nhánh; actor dùng reparameterization gradient qua action
sau xử lý.

Numerics version 2 bỏ guard tuyệt đối 1e-10: guard này từng biến các action
rất nhỏ thành zero và làm mất nhánh xác suất nguồn. Công thức bán kính được
viết lại để tránh phép trừ hai số gần bằng nhau. Nhánh lấy mẫu giữ log-density
ổn định từ Gaussian gốc để không phải đảo atanh của một giá trị đã bão hòa.

Nếu vị trí nằm đúng trên mặt tường/biên, các hướng bị chặn có D = 0 và cùng
trở thành action zero. Khi đó log-prob tại zero là log của tổng xác suất các
góc phần tư bị chặn, tính từ Gaussian CDF. Đây là khối xác suất, không phải
mật độ Gaussian tại tọa độ zero. Actor dùng score-function estimator có
baseline V tại những state này; các state trong vùng trống vẫn dùng
reparameterization. SAC dùng Q tại action zero làm baseline chỉ phụ thuộc
state; các bản DAC dùng V. Đạo hàm log-CDF ở đuôi âm lớn được tính ổn định bằng
Mills ratio. atanh vẫn dùng guard miền mở 1e-12.

Replay của refine lưu thêm phase cửa cho mỗi transition. Khi tính loss,
processor dùng layout lúc thu transition đó, kể cả khi batch trộn nhiều
phase. Phase chỉ là thông tin nội bộ của processor; observation và đầu vào
network vẫn chỉ là (x,y). Không xử lý lại action replay theo layout hiện tại.

Kiểm tra loss, gradient và đường đi va chạm được thực hiện ngoài vòng train.
Không thay inf/nan bằng zero và không clip target V để che lỗi.

## Chạy và theo dõi

```sh
python train.py --config-name custom_v3_refine variant=refine/sac mode=steady seed=42 wandb_cfg.run_name=maze_437
```

Notebook `kaggle/dac-aes.ipynb` có 15 sessions, mỗi session đủ seeds 42–47.
Chỉ session 1 được bật ban đầu. Giữ nguyên các cell setup và credentials.
Mỗi session là một dòng lệnh nối sáu runs bằng `&&`; lỗi một run thì dừng.

- Manifest: `experiments/maze_custom_v3_refine.json`.
- W&B group: `maze_custom_v3_refine_<mode>_fix2`.
- Outputs: `results/maze_custom_v3_refine_fix2/<mode>/<model>/seed_<seed>/`.
- Sheet: `Maze custom v3 refine` trong workbook quản lý thực nghiệm.

Vòng train không quét loss/gradient tìm inf/nan, kiểm tra lại đường đi,
hoặc tính các metric chẩn đoán displacement ở từng step.

Đây là protocol riêng revision 1; không ghi đè runs hoặc cache v3 revision 2.
Các run fix2 có `training.action_processing_version = 2` trong W&B config.
Group và thư mục fix2 tách khỏi các run refine trước bản sửa.
Giữ nguyên ID, cấu hình thực nghiệm và đường dẫn của cả 90 runs.
Khi tương tác, policy chỉ lấy action sau xử lý; không tính log-prob rồi bỏ đi.
Log-prob vẫn được tính trong các loss cần dùng.

## Kiểm tra bản sửa numerics 2

- Tái hiện lỗi trên CUDA ở seed 46, step 6719: log-prob sai -4.406e19 làm
  target V lên 2.203e19 và bình phương sai số tràn float32.
- Batch lỗi đã được chạy lại với loss và backward hữu hạn.
- Seed 46 chạy lại trên RTX 4050 đến 12.000 steps, kiểm tra loss/gradient
  ở từng update, không xuất hiện inf/nan.
- Cả 6 seeds 42–47 qua hồi quy trên GPU: 300 updates/seed với batch lỗi,
  thêm 40 updates/seed tại mặt tường, góc và các khoảng cách rất nhỏ tới biên.
- Tổng khối xác suất và mật độ được kiểm tra bằng tích phân Monte Carlo;
  đạo hàm log xác suất zero tại biên phẳng khớp giá trị sqrt(2/pi).

Đây là kiểm tra hồi quy và một run CUDA ngắn, chưa phải xác nhận đủ
6 runs × 150.000 steps. CUDA được yêu cầu khi bật training.cuda; refine
không âm thầm chuyển sang CPU nếu cấu hình đang yêu cầu GPU.

## Kiểm tra mở rộng 90 runs

- Đối chiếu lịch cửa và target với v3 ở cả 3 modes × 6 seeds; kiểm tra
  reset giữ clock, random target theo episode và đưa agent khỏi cửa đóng.
- Cả 15 model/mode qua 24 updates CUDA/batch 256, trộn các phase replay,
  gồm state đúng trên biên, góc và vị trí từng gây lỗi numerics.
- Vòng train thực chạy ngắn trên CUDA ở cả 3 modes, qua bốn lần drift
  với mốc rút ngắn; loss, gradient, JSON log và displacement đều hợp lệ.
- DAC–steady sau refactor cho loss và toàn bộ tham số network sau một
  update giống hệt bản trước. Giữ sự kiện đổi cửa khi reward trùng mốc drift.
- Đối chiếu đủ 90 lệnh notebook với manifest: không trùng ID, 15 sessions,
  mỗi session một dòng lệnh chạy 6 seeds. Các kiểm tra ngắn không thay cho
  chạy đủ 150k steps.
