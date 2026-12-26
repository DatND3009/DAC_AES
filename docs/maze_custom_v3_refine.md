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

## Action tại điểm chạm và epsilon

Actor lấy mẫu Gaussian rồi qua tanh. Nếu đoạn di chuyển xuyên tường,
processor cắt đoạn tại điểm chạm đầu tiên và trả `(dx, dy)` tới điểm đó.
Nếu đã sát tường và hướng vào tường thì displacement bằng zero.

Với action đã cắt `a`, dùng `z = atanh(a)` và `epsilon = (z - mean) / std`
để tính log-prob Gaussian với Jacobian tanh như thường. Đây là log-prob
Gaussian đánh giá tại action đã sửa. Khi action hợp lệ từ đầu, sample giữ
latent gốc. Với replay, actor tính log-prob từ action đã lưu. Gradient
actor đi qua action đã xử lý theo reparameterization.

`atanh` dùng giá trị float64 kế sát biên khi action bằng `±1`. Log-prob
và MSE refine dùng float64 để tránh tràn khi bình phương giá trị lớn.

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
W&B config dùng `training.action_processing_version = 4` cho bản cắt tại
tường và tính lại epsilon. Giữ tên group để tra cứu các runs theo cùng ID.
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

## Kiểm tra 90 runs ở bản gập trước đây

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
