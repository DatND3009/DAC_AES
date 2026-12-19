# DAC_AES

Thí nghiệm pure exploration trên **maze DAC gốc đủ 4 phòng, 100 × 100**.
Đợt hiện tại chỉ chạy **steady**, so sánh **SAC v2** và **DAC**, mỗi mô hình
5 seed ghép cặp **42–46**: tổng cộng **10 run**, 300.000 bước/run.

Maze được khôi phục từ `GME_NP_pure` trong bytecode môi trường do tác giả
DAC công bố. Tường và cửa dùng đúng chỉ số của tác giả, không còn lấy xấp xỉ
nửa dưới từ hình. State/action liên tục, bắt đầu ở (0.5, 0.5), reward luôn
bằng 0 và reset vị trí mỗi 1.000 bước. Adapter Gymnasium gọi trực tiếp core
GridMap cho chuyển động, va chạm, làm tròn giao điểm lưới và reset.

## Chạy local

Dùng Python của `../.venv` dùng chung với SAC_AES:

```powershell
& ..\.venv\Scripts\python.exe train.py drift=steady variant=sac seed=42
& ..\.venv\Scripts\python.exe train.py drift=steady variant=dac seed=42
& ..\.venv\Scripts\python.exe train.py -m drift=steady variant=sac,dac seed=42,43,44,45,46
```

Lệnh cuối chạy cả 10 run tuần tự. Thêm `wandb_cfg.mode=disabled` để chạy
chỉ với file local, hoặc `wandb_cfg.mode=offline` để lưu W&B offline.
Run directory đã tồn tại sẽ báo lỗi. Đổi `output_dir=results_luot_2`
nếu cần chạy một đợt khác.

## Kaggle

Dùng [kaggle.ipynb](kaggle.ipynb). Có 10 dòng lệnh: SAC v2 và DAC, mỗi
mô hình seed 42–46, tất cả steady. Giữ một dòng `!python` hoạt động và
comment chín dòng còn lại bằng `#`, mỗi phiên Kaggle chạy một run.

Bật Internet, cấp quyền secret `WANDB_API_KEY` và đẩy code mới lên GitHub
trước khi chạy. Log nằm trong project `DAC_AES`, group `maze4_steady`.

## Thuật toán và thiết lập

- SAC v2: hai Q online, hai Q target, **không có V**; tự học temperature với
  target entropy -2. Mỗi bước học cập nhật actor một lần, không dùng lịch
  trễ/lặp từ AES. Đối chiếu repo Softlearning chính thức, commit
  `a2fd8074058e9e0fdfee490ee154396b63e47eba`.
- DAC: Q1/Q2, V/V target và ratio network; hệ số trộn 0.5, temperature 1.0.
  Actor và V target dùng min(Q1,Q2); V target có thêm entropy hỗn hợp
  policy/replay, clip phần replay trong [-2,2]. Nguồn là repo tác giả
  `seungyulhan/dac`, commit `3595d8724ac47486812c7067bce3459f65268af7`;
  actor đã đổi từ Q1 trong repo sang min(Q1,Q2) theo mô tả của paper.
  Ratio được clamp vào [1e-6, 1-1e-6] trước mọi phép log.
- Đây là bản port PyTorch của các phép cập nhật upstream. Hai policy dùng
  Gaussian tanh, log std clip [-20,2], hai tầng ReLU 256.
- Chung: gamma 0.999, tau 0.005, Adam 3e-4, batch 256, replay 1e6,
  warm-up 1.000 bước uniform. Mạng nhận raw (x,y). Episode hết thời gian
  vẫn bootstrap từ quan sát cuối trước reset.

`configs/variant/*.yaml` khởi tạo model bằng Hydra `_target_`.
Các profile AES vẫn được giữ cho công việc sau nhưng không nằm trong đợt 10 run.
`drift=drift` vẫn trỏ đến môi trường nửa maze cũ; chưa thiết kế lại drift
cho maze 4 phòng.

## Kết quả và tracking

Run mới ghi vào `results/dac_four_rooms/steady/<variant>/seed_<seed>/`,
tách khỏi thư mục kết quả maze nửa trước đây.

- `run.json`: cấu hình, phiên bản thư viện, layout và commit nguồn.
- `coverage.jsonl`: số ô đã ghé, temperature, entropy ước lượng và loss.
- `visits_*.npz`: histogram 100×100 tại 5k, 50k và 300k;
  `cumulative[y,x]` là số lượt ghé toàn run,
  `per_phase[0,y,x]` là histogram steady.
- `summary.json`: coverage cuối và thời gian đến lần đầu qua một cửa.
- `actor.pt`: trọng số actor cuối run; không phải checkpoint để resume toàn bộ training.

Mỗi bước đếm vị trí sau action bằng floor rồi clip chỉ số ở biên.
Không đếm thêm vị trí reset. Log/histogram chỉ lấy trajectory train,
không chạy thêm evaluation episode. Trường `door=A` trong schema cũ biểu thị
phase steady; cả bốn cửa của maze luôn mở cố định.

W&B dùng `env_step` làm trục ngang; `policy_entropy` là trung bình minibatch
của `-log pi`, DAC có thêm `mixture_entropy`.
Kết thúc run, artifact `<run_id>-results` chứa metadata, log, histogram và actor.
Ở chế độ online, code chờ upload được commit rồi xóa các version cũ hơn
trong đúng collection của run đó.
