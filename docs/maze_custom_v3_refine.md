# Maze custom v3 refine — SAlpha

90 runs gồm 5 model × 3 mode × 6 seeds (42–47), 150.000 steps/run.
Đợt đầu bật DAC–steady seeds 42, 43, 44 (maze_431–maze_433) trong một
session, một dòng lệnh. Các session tiếp theo đang comment trong notebook.

Hai target ở phòng phải và phòng trên, fixed tại (75,25), (25,75).
Vào target nhận +1, kết thúc episode và reset về (0.5,0.5).
Đồng hồ train tiếp tục tới 150k steps qua các lần reset.

- steady giữ cửa và target cố định.
- drift_fixed giữ target cố định, đổi cửa tại 30k/60k/90k/120k.
- drift_random dùng cùng lịch cửa và random lại hai target sau reward/reset.

SAC v2 và bốn bản DAC dùng cùng SAlpha. DAC cố định alpha = 0.5,
beta = 1. Dynamic beta giữ alpha = 0.5. Dynamic alpha giữ beta = 1.
Dynamic alpha+beta học cả hai. Cấu hình mạng và optimizer giữ theo manifest.

## SAlpha trong maze

Nguồn là Kasaura et al., IEEE RA-L 2023, mục III-C.2, phương trình (15),
https://arxiv.org/html/2304.08743#S3.SS3.SSS2.

Theo cách lấy mẫu của SAlpha trong paper, actor lấy Gaussian trực tiếp rồi
chiếu dọc tia từ action zero. Miền hợp lệ là displacement trong [-1,1]²
trước vật cản đầu tiên. Nếu mẫu vượt miền hợp lệ, cả dx và dy được rút
cùng tỷ lệ tới điểm chạm rồi lùi trên cùng tia. Khoảng lùi theo phương
vuông góc mặt tường tối đa 0.0001 ô, không quá nửa khoảng cách còn lại.
nextafter hướng về zero giữ phép làm tròn ở phía trong. Chỉ tường vật lý
có khoảng lùi này, biên action [-1,1] vẫn chiếu đúng biên.
Ngưỡng kiểm tra va chạm vẫn là tường thật, không phải mặt đã lùi.
Warm-up dùng cùng processor.
Môi trường, replay, Q và ratio dùng action cuối.

Log-prob gồm hai trường hợp.

- Trong miền trống dùng mật độ Gaussian 2D.
- Trên mặt tường hoặc biên action dùng mật độ dọc mặt. Tại điểm chạm b,
  q(b) = |b_normal| × integral từ 1 đến vô cực của t × p(t b) dt.
  Tích phân Gaussian 2D được tính giải tích trong log-space. Nếu điểm
  cuối a = k b do lùi khỏi tường, mật độ trên mặt lùi là q(b)/k vì
  chiều dài mặt được co theo k. Code dùng log q(b) - log k. Không lấy
  mật độ Gaussian tại a thay cho tích phân.

Đã bỏ nhánh tổng xác suất các hướng bị chặn tại action zero.

Khoảng lùi và hệ số đổi mật độ là phần ghép SAlpha với cách xử lý tường
của maze. Không phải bản sao nguyên xi môi trường của paper.
Phần entropy ghép diện tích trong miền và chiều dài mặt với trọng số 1.
Hàm radial_integral_gaussian và các hằng số trong dac_aes/salpha.py được
lấy nguyên từ alpha_distribution.py của tác giả, commit
c6c09f8c22740c40b573f7e04afd37288cb0b31e. Giữ epsilon=1e-300 và phép
tính erf của mã gốc. Đã bỏ backward log-CDF và khai triển đuôi tự viết.
Nguồn: https://github.com/omron-sinicx/action-constrained-RL-benchmark/blob/c6c09f8c22740c40b573f7e04afd37288cb0b31e/action_constrained_rl/nn/additional_layers/alpha_distribution.py.
Giấy phép gốc tại licenses/SAlpha-MIT.txt.
Phần ghép dùng darea của AlphaGaussianDistribution cho mặt ngang/dọc
của maze, cộng hệ số đổi mật độ do khoảng lùi đã nêu ở trên. Không lấy
toàn bộ SB3 training pipeline hoặc thay loss DAC bằng loss SAC.
Tọa độ, sampling và log-prob dùng float64, mạng tính
float32. MSE refine bình phương ở float64. Gradient đi qua action sau
chiếu theo cách reparameterization của bản SAlpha.
Replay lưu phase để transition được chấm theo layout cửa lúc thu mẫu.

## Cấu hình chạy

Protocol vẫn là maze_custom_v3_refine, revision 1.
W&B config ghi training.action_processing_method=salpha và
training.action_processing_version=7. env.wall_backoff=0.0001.

- Manifest tại experiments/maze_custom_v3_refine.json.
- Notebook tại kaggle/dac-aes.ipynb.
- W&B group là maze_custom_v3_refine_<mode>_salpha.
- Thư mục là results/maze_custom_v3_refine_salpha/<mode>/<model>/seed_<seed>/.
- Tab là Maze custom v3 refine trong DAC_AES Exps.xlsx.

90 mã runs là maze_431–maze_520. Notebook tách DAC–steady thành 3 seeds
đầu và 3 seeds còn lại, tiếp theo là 14 nhóm sáu seeds, tổng 16 session.
Chỉ session đầu đang bật. Mỗi session dùng một dòng lệnh nối bằng &&.
Đã đối chiếu cú pháp, ID và cấu hình bằng đọc tĩnh. Bản SAlpha này chưa
được chạy train hoặc kiểm thử số trên máy.
