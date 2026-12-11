# DAC_AES

Thí nghiệm khám phá trên nửa dưới của mê cung 4 phòng trong Hình 1(a) của DAC.
Bản đồ là 100 × 50, vị trí và action liên tục, reward luôn bằng 0. Một run có
300.000 bước và reset vị trí sau mỗi 1.000 bước. Steady giữ cửa A. Drift dùng
A → B → C, sau khi hoàn thành bước 100.000 và 200.000. Các tọa độ tường được
đọc xấp xỉ từ hình trong paper.

## Chạy

Từ thư mục DAC_AES, dùng Python của `../.venv` dùng chung với SAC_AES.

```powershell
& ..\.venv\Scripts\python.exe train.py drift=drift variant=dac_aes
& ..\.venv\Scripts\python.exe train.py -m drift=steady,drift variant=sac,sac_aes,dac,dac_aes
```

Lệnh thứ hai chạy tám tổ hợp tuần tự. Seed nằm trong `configs/config.yaml`,
mặc định là 42. Có thể đổi bằng `seed=43` hoặc thêm `seed=42,43,44` trong
chế độ `-m`. Một thư mục kết quả đã tồn tại sẽ báo lỗi. Dùng
`output_dir=results_luot_2` để lưu lượt mới.

## Thiết lập

- SAC dùng hai Q online, hai Q target và tự điều chỉnh nhiệt độ. SAC+AES
  dùng scheduler dựa trên TD residual của hai Q.
- DAC dùng hai Q, V, V target và ratio network. Actor dùng Q1 như repo
  tác giả. Đích V dùng min(Q1, Q2) và entropy hỗn hợp của policy và replay.
  Cả DAC và DAC+AES cố định hệ số trộn ở 0,5. Nhiệt độ của DAC là 1,0 theo
  mặc định. DAC+AES dùng nhiệt độ AES cho actor và đích V. Hai biến thể DAC
  tính Q/V theo đơn vị reward gốc, phù hợp cả khi reward bằng 0.
- Các biến thể dùng cùng replay, kích thước mạng, số bước warm-up và bản đồ
  ghép cặp. Runner đưa tọa độ về [-1,1] trước khi đưa vào mạng. Việc đếm ô
  dùng tọa độ môi trường. Hết thời gian episode vẫn bootstrap từ quan sát
  cuối trước khi reset. Tốc độ, ngân sách và seed có thể đổi bằng Hydra.

## W&B

Hydra gửi log vào [datndteam/DAC_AES](https://forge.coreweave.com/wandb/datndteam/DAC_AES)
với group `maze`. Các lệnh Kaggle đặt ID `maze_01` đến `maze_08` bằng
`wandb.run_id=...`. Run đơn không truyền ID thì dùng ID do W&B sinh.
Với Hydra `-m`, ID được đánh số theo thứ tự job, từ `maze_01` mặc định.
Dùng `wandb.run_prefix=maze_v2` cho một sweep mới.
Một ID trùng sẽ nối lịch sử vào run W&B hiện có và dùng lại collection của run đó.

Mỗi profile `configs/variant/*.yaml` khai báo model bằng `_target_`.
Hai profile AES kế thừa profile gốc rồi gắn scheduler qua Hydra.
Ví dụ, chỉnh hệ số trộn bằng `variant.agent.mix_weight=0.6` với DAC,
hoặc chỉnh phân vị AES bằng `aes.config.q=0.95` với biến thể có AES.

Trên Kaggle, thêm và cấp quyền cho secret `WANDB_API_KEY` trong notebook.
Trên máy local, đặt biến môi trường cùng tên hoặc đăng nhập SDK W&B. Dùng
`wandb.mode=disabled` để chạy chỉ với file local hoặc `wandb.mode=offline`
để lưu log W&B vào máy.

Các đường temperature, entropy ước lượng, loss, TD proxy AES và số ô
đã ghé dùng `env_step` làm trục ngang. `policy_entropy` là trung bình
minibatch của `-log π`. Hai biến thể DAC còn có `mixture_entropy`, theo
ước lượng entropy DAC đã clip phần từ replay.

Khi run kết thúc, collection `<run_id>-results` nhận artifact chứa
metadata, đường độ phủ, histogram và actor. Ở chế độ online, code đợi
upload xác nhận rồi xóa các version cũ hơn trong chính collection đó.
Tài khoản cần quyền xóa version trong project.

## Kết quả

Mỗi run ghi vào `results/<mode>/<variant>/seed_<seed>/`.

- `coverage.jsonl` lưu số ô đã ghé trong cả run và trong đoạn hiện tại,
  nhiệt độ, loss và các thống kê AES tại mốc log.
- `visits_*.npz` lưu histogram lượt ghé theo ô tại 5k, 50k, cuối run và ngay
  trước hai lần đổi cửa. Mảng `cumulative[y,x]` là tổng toàn run đến mốc đó.
  `per_phase[phase,y,x]` là số lượt ghé trong từng đoạn. Mỗi bước tính một
  lượt ghé theo vị trí sau action, kể cả khi đụng tường và đứng yên.
- `summary.json` lưu độ phủ cuối và thời gian đến lần đầu qua cửa theo
  từng đoạn. Giá trị `null` nghĩa là chưa quan sát được lần qua cửa trong
  đoạn đó. `run.json` lưu cấu hình đã dùng và `actor.pt` lưu actor cuối run.

Số liệu được thu trên trajectory train. Các mốc log và lưu histogram không
chạy thêm episode.

[DAC gốc](https://github.com/seungyulhan/dac/tree/3595d8724ac47486812c7067bce3459f65268af7) ·
[Paper DAC](https://proceedings.mlr.press/v139/han21a/han21a.pdf) ·
[Mã AES](https://github.com/WtxwNs/AES/tree/44db8ef79061bf26a17f2b5f330c1ec5201e2e3c)
