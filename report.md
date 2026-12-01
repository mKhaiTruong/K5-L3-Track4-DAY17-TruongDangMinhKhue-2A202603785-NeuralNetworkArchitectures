# Báo cáo Day 17

Số ảnh train: `n_train = 55000` (mặc định) cho mọi lượt, 2 epoch. Máy: laptop Windows 11, CPU, `torch 2.15.0+cpu`.

## 1. MLP và CNN

| Model | Tham số | val_acc qua 3 seed |
|---|---:|---:|
| raw_mlp | 50,890 | 95.26 ± 0.37 % |
| cnn w8-flatten | 9,098 | 98.12 ± 0.16 % |

CNN dùng ít hơn MLP khoảng 5.6 lần số tham số nhưng `val_acc` cao hơn 2.86 điểm phần trăm. CNN kết hợp **weight sharing**, **local connectivity** và **pooling**:

- **Local connectivity**: mỗi neuron chỉ nhìn một ô 3×3 thay vì cả 784 pixel như MLP.
- **Weight sharing**: cùng một kernel 3×3 được dùng cho mọi vị trí. `unfold` tách ảnh thành các cột, mỗi cột là một ô 3×3, rồi cùng một ma trận trọng số nhân với tất cả các cột. Một nét (ngang, cong...) chỉ cần học một lần và nhận ra được ở mọi chỗ.
- **Pooling**: giảm ảnh 28→14→7 nên lớp phân loại cuối nhỏ hơn.

Nhờ đó CNN giảm mạnh số tham số mà vẫn khai thác tốt đặc trưng không gian của ảnh, nên chính xác hơn MLP. Ngược lại, MLP có một trọng số riêng cho mỗi cặp (pixel, neuron) và phải học lại cùng một nét ở từng vị trí.

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| raw_mlp | 94.90 % | 95.28 % | +0.38 |
| cnn | 98.22 % | 94.50 % | −3.72 |

MLP không khai thác quan hệ không gian: nó duỗi ảnh thành vector 784 số và không biết pixel nào nằm cạnh pixel nào. Vì vậy một hoán vị cố định chỉ đổi thứ tự đầu vào và MLP gần như không bị ảnh hưởng. Mức +0.38 điểm nằm trong khoảng dao động giữa các seed (± 0.37). Ngược lại, CNN phụ thuộc vào đặc trưng cục bộ. Sau khi xáo, mỗi ô 3×3 chỉ còn chứa những pixel không liên quan về mặt không gian, nên kernel không còn bắt được nét hay góc. Lợi thế của local connectivity và weight sharing mất đi, và độ chính xác giảm 3.72 điểm. Điều này cho thấy CNN mạnh chính nhờ vị trí tương đối giữa các pixel.

## 3. Thử nghiệm ở seed 0

Ngưỡng: `val_acc` CNN gốc seed 0 = 98.22 % → ngưỡng = **97.72 %**.

| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---:|---:|---:|---:|---:|:---:|
| cnn | w8-flatten (gốc) | 98.22 % | 61.52 % | 9,098 | 0.276 | 18.4 | – |
| cnn | w8-flatten-aug2 | 98.06 % | **90.96 %** | 9,098 | 0.313 | 19.8 | ✅ |
| cnn | w8-flatten-bn | 98.16 % | 63.94 % | 9,146 | 0.387 | 20.1 | ✅ |
| cnn | w8-gap | 66.14 % | 64.82 % | 1,418 | 0.440 | 18.4 | ❌ |
| lstm | default | 96.78 % | 46.78 % | 24,714 | 0.262 | 6.2 | ❌ |

- **augment 2**: giữ nguyên kiến trúc và số tham số, chỉ dịch ngẫu nhiên ±2 pixel ảnh train. `val_shift4` tăng gần 30 điểm, `val_acc` chỉ giảm 0.16 điểm.
- **BatchNorm**: giữ `val_acc` nhưng gần như không cải thiện khả năng chịu dịch (+2.4 điểm) và chậm hơn khi dự đoán.
- **GAP head**: GAP lấy trung bình mỗi feature map nên loại bỏ thông tin không gian. Nhờ vậy model ít nhạy với dịch ảnh (val 66.14 % ≈ shift4 64.82 %). Nhưng cách này cũng làm mất thông tin hữu ích cho việc phân loại, ví dụ nét nằm ở trên hay dưới chữ số. Thêm vào đó, chỉ 1,418 tham số với 2 epoch là chưa học đủ, nên model bị underfit nặng (66 %).
- **LSTM (kiến trúc khác)**: đọc 28 hàng tuần tự với 24,714 tham số, gấp 2.7 lần CNN. Train nhanh hơn CNN 3 lần (6.2 s so với 18.4 s), nhưng `val_acc` thấp hơn 1.44 điểm và `val_shift4` chỉ 46.78 %. LSTM xử lý ảnh như một chuỗi tuần tự. Khi ảnh dịch ngang, mỗi hàng (mỗi bước của chuỗi) có nội dung bị lệch đi; khi ảnh dịch dọc, đặc trưng xuất hiện ở bước khác trong chuỗi. Model phải học lại các mẫu này. CNN dùng kernel trượt để nhận ra cùng một đặc trưng ở nhiều vị trí, nên chịu dịch ảnh tốt hơn.

## 4. Cấu hình đề xuất

- **Chọn `cnn` · `w8-flatten-aug2`** (`--model cnn --augment 2`). Trong hai cấu hình đạt ngưỡng `val_acc` ở seed 0 (aug2 và bn), aug2 có `val_shift4` cao nhất (90.96 % so với 63.94 %). Việc chọn chỉ dựa trên tập val; tập test chỉ dùng để báo cáo.
- Kết quả qua ba seed (0, 1, 2):

| Config | val_acc | val_shift4 | test_acc | shift4_acc (test) | p95_ms |
|---|---:|---:|---:|---:|---:|
| cnn w8-flatten (gốc) | 98.12 ± 0.16 % | 60.35 ± 1.54 % | 98.45 ± 0.09 % | 62.95 ± 1.17 % | 0.276 |
| cnn w8-flatten-aug2 | 97.94 ± 0.12 % | 90.08 ± 0.78 % | 98.52 ± 0.06 % | 91.09 ± 0.59 % | 0.302 |

  Augmentation giúp CNN học các feature ít phụ thuộc vào vị trí tuyệt đối, nên model tổng quát tốt hơn với ảnh bị dịch. Dù lúc train chỉ dịch ±2 pixel, kết hợp với max-pool (vốn chịu được dịch nhỏ), model vẫn đạt khoảng 91 % ở ảnh dịch 4 pixel, cao hơn CNN gốc khoảng 28–30 điểm. Đổi lại, `val_acc` giảm 0.18 điểm. Mức này nhỏ hơn độ lệch chuẩn giữa các seed (± 0.12–0.16), nên không kết luận được là kém hơn, và đây là đánh đổi đáng để model ổn định hơn trong thực tế. Số tham số giữ nguyên, thời gian train và độ trễ dự đoán gần như không đổi. Trên test, `test_acc` của hai cấu hình gần như bằng nhau (98.45 % so với 98.52 %), nhưng `shift4_acc` tăng từ 62.95 % lên 91.09 %.
- **Rủi ro**: model mới chỉ được dạy chịu dịch tối đa ±2 pixel theo hai chiều. Ngoài thực tế, ví dụ một app chụp ảnh số viết tay trên giấy, ảnh có thể bị xoay, to/nhỏ khác nhau, nét dày mỏng không đều hoặc nền trắng thay vì nền đen như MNIST. Đây là những biến đổi mình chưa đo, nên độ chính xác có thể giảm mạnh mà tập val/test của MNIST không phát hiện được. Ngay cả với dịch 4 pixel, model vẫn sai khoảng 9 % ảnh.

## 5. Bonus: Diffusion

- Chạy `python diffuse.py --epochs 3` trên Kaggle (GPU T4): U-Net tí hon 349,633 tham số, `T = 200`, train trên 55,000 ảnh hết 48.4 s. Lấy mẫu bằng DDIM (`eta = 1`), mỗi lần sinh 64 ảnh, seed 0.

| network_calls | Thời gian cho 64 ảnh | ms / lần gọi | Ảnh |
|---:|---:|---:|---|
| 200 | 1.40 s | 7.0 | `samples_200.png` |
| 20 | 0.13 s | 6.4 | `samples_20.png` |
| 5 | 0.03 s | 6.4 | `samples_5.png` |

- **Thời gian**: mỗi lần gọi mạng tốn gần như cố định (~6.4–7.0 ms cho batch 64), nên tổng thời gian tăng tuyến tính theo số bước. Giảm từ 200 xuống 20 bước thì nhanh hơn khoảng 10 lần, xuống 5 bước thì nhanh hơn khoảng 45 lần.
- **Chất lượng ảnh**:
  - 200 bước: nét sạch, nền đen gọn, nhiều chữ số đọc được (0, 3, 4, 6, 7...). Vẫn còn vài nét méo vì model chỉ train 3 epoch.
  - 20 bước: gần bằng bản 200 bước, nét hơi dày và loang hơn, số chữ số khó đọc tăng nhẹ.
  - 5 bước: ảnh mờ, nét lởm chởm như còn hạt nhiễu, hình dạng chữ số chỉ đoán được.
- **Giải thích**: mỗi bước, model chỉ khử được một phần nhiễu. Khi có nhiều bước, mỗi bước chỉ cần sửa một chút nên sai số nhỏ và được bước sau sửa tiếp. Khi chỉ có 5 bước, mỗi bước phải nhảy một đoạn rất xa trên lịch nhiễu, dự đoán của model ở mức nhiễu lớn còn thô nên sai số tích lũy lại thành ảnh mờ. Với model này, 20 bước là điểm cân bằng tốt: mất ít chất lượng nhưng nhanh hơn 10 lần.

## 6. Thử thêm kiến trúc (for fun)

- Chạy thêm trên Kaggle (CPU), seed 0, 2 epoch, ghi riêng vào `extra.csv` để không lẫn với `results.csv`. Máy khác máy local nên `train_s` và độ trễ chỉ nên so giữa các dòng trong bảng này. Hai dòng CNN lấy từ `results.csv` để đối chiếu độ chính xác.

| Model | Config | Params | val_acc | val_shift4 | test_acc | shift4_acc (test) | train_s | p95_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cnn (gốc, local) | w8-flatten | 9,098 | 98.22 % | 61.52 % | 98.43 % | 63.22 % | – | – |
| cnn (local) | w8-flatten-aug2 | 9,098 | 98.06 % | 90.96 % | 98.58 % | 91.76 % | – | – |
| cnn_attn | default | 15,306 | 97.66 % | 88.22 % | 98.02 % | 89.66 % | 29.0 | 1.087 |
| vit | default | 19,594 | 93.30 % | 55.68 % | 93.31 % | 56.95 % | 25.4 | 2.058 |
| rnn | default | 13,066 | 92.10 % | 51.94 % | 92.65 % | 51.57 % | 9.2 | 0.642 |
| gru | default | 22,762 | 97.14 % | 52.64 % | 97.73 % | 51.47 % | 21.3 | 1.451 |
| mamba | default | 18,474 | 96.26 % | 39.96 % | 96.84 % | 41.39 % | 149.9 | 8.158 |
| row_tf | default | 19,306 | 95.94 % | 31.88 % | 96.67 % | 31.75 % | 15.4 | 1.158 |
| cnn_attn | default-aug2 | 15,306 | 97.54 % | **95.10 %** | 97.95 % | **95.90 %** | 24.7 | 1.133 |
| vit | default-aug2 | 19,594 | 89.68 % | 68.92 % | 90.76 % | 70.22 % | 24.5 | 1.836 |
| mamba | default-aug2 | 18,474 | 96.62 % | 83.64 % | 97.37 % | 84.32 % | 155.1 | 8.344 |

- **cnn_attn chịu dịch tốt nhất, kể cả khi chưa augment** (`val_shift4` 88.22 % so với 61.52 % của CNN gốc). Model này dùng cùng conv stem với CNN, sau đó cho 49 vị trí (7×7) đi qua một khối self-attention rồi **lấy trung bình** tất cả vị trí trước khi phân loại. Bước lấy trung bình giống GAP nên ít phụ thuộc vào vị trí tuyệt đối. Khác với GAP head ở mục 3 (bị underfit, 66 %), attention cho phép các vị trí trao đổi thông tin với nhau trước khi gộp, nên model vẫn đủ mạnh (`val_acc` 97.66 %). Thêm augment ±2 thì `val_shift4` lên 95.10 %, cao hơn cấu hình mình chọn ở mục 4 khoảng 4 điểm. Đổi lại, model có gần gấp đôi tham số, `val_acc` thấp hơn khoảng 0.5 điểm và chậm hơn khi dự đoán.
- **Các model đọc ảnh theo hàng (rnn, gru, mamba, row_tf) đều chịu dịch kém** (32–53 %), giống LSTM ở mục 3: dịch ảnh làm lệch nội dung từng hàng và đổi thứ tự bước trong chuỗi. `row_tf` tệ nhất (31.88 %), có thể vì positional embedding gắn chặt mỗi hàng với một vị trí cố định. `gru` có `val_acc` cao nhất nhóm (97.14 %) nhưng cũng cần nhiều tham số nhất (22,762).
- **ViT** chỉ đạt 93.30 % sau 2 epoch. ViT không có sẵn giả định "điểm gần nhau thì liên quan" như kernel của CNN, nên cần nhiều dữ liệu và epoch hơn để học. Khi thêm augment, `val_shift4` tăng (55.68 → 68.92 %), nhưng `val_acc` giảm còn 89.68 %: với 2 epoch, model chưa học kịp bài toán vốn đã khó hơn khi ảnh bị dịch.
- **Mamba**: augment giúp rất nhiều (`val_shift4` 39.96 → 83.64 %, `val_acc` còn tăng nhẹ). Nhưng train chậm nhất (~150 s, gấp khoảng 5–10 lần các model khác) và dự đoán chậm nhất (p95 8.2 ms). Nguyên nhân là `selective_scan` mình viết bằng vòng lặp Python qua từng bước của chuỗi, không có kernel song song như bản Mamba thật.
- **Kết luận**: augment giúp mọi kiến trúc chịu dịch tốt hơn, nhưng mức tăng phụ thuộc vào kiến trúc. CNN + attention + aug2 là cấu hình chịu dịch tốt nhất mình thử. Mình vẫn giữ đề xuất ở mục 4 vì cấu hình đó được so sánh qua 3 seed, còn các dòng ở đây chỉ chạy 1 seed (seed 0) nên chưa đủ chắc để đổi lựa chọn.
