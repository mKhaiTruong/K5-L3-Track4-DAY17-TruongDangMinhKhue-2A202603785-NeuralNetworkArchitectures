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
