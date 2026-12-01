# Báo cáo Day 17

Số ảnh train: `n_train = 55000` (mặc định) cho mọi lượt, 2 epoch. Máy: laptop Windows 11, CPU, `torch 2.15.0+cpu`.

## 1. MLP và CNN

| Model | Tham số | val_acc qua 3 seed |
|---|---:|---:|
| raw_mlp | 50,890 | 95.26 ± 0.37 % |
| cnn w8-flatten | 9,098 | 98.12 ± 0.16 % |

CNN dùng ít hơn MLP khoảng 5.6 lần số tham số nhưng có `val_acc` cao hơn 2.86 điểm phần trăm. MLP có một trọng số riêng cho mỗi cặp (pixel, neuron), nên mỗi nét bút phải được học lại ở từng vị trí trong ảnh. CNN dùng **chung một kernel 3×3** cho mọi vị trí: `unfold` tách ảnh thành các ô 3×3, rồi cùng một ma trận trọng số nhân với mọi ô. Model chỉ cần học "nét ngang", "nét cong"... một lần và dùng lại ở mọi chỗ. Nhờ vậy CNN cần ít tham số hơn, học nhanh hơn trên cùng lượng dữ liệu và tổng quát tốt hơn.

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| raw_mlp | 94.90 % | 95.28 % | +0.38 |
| cnn | 98.22 % | 94.50 % | −3.72 |

MLP gần như không đổi: nó duỗi ảnh thành vector 784 số và không biết pixel nào nằm cạnh pixel nào, nên một hoán vị cố định chỉ đổi thứ tự đầu vào. Model vẫn học được tương đương, và mức +0.38 điểm nằm trong khoảng dao động giữa các seed (± 0.37). CNN giảm 3.72 điểm vì kernel 3×3 giả định các pixel kề nhau có liên quan (tạo thành nét, góc). Sau khi xáo, một ô 3×3 chứa các pixel ngẫu nhiên ở xa nhau, nên lợi thế cục bộ và weight sharing không còn tác dụng. CNN mạnh chính nhờ vị trí tương đối giữa các pixel.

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
- **GAP head**: bỏ thông tin vị trí nên ít nhạy với dịch (val ≈ shift4), nhưng chỉ còn 1,418 tham số và 2 epoch là chưa đủ, nên model bị underfit nặng (66 %).
- **LSTM (kiến trúc khác)**: đọc 28 hàng tuần tự với 24,714 tham số, gấp 2.7 lần CNN. Train nhanh hơn CNN 3 lần (6.2 s so với 18.4 s), nhưng `val_acc` thấp hơn 1.44 điểm và `val_shift4` chỉ 46.78 %. Khi ảnh dịch ngang, mọi hàng đều đổi nội dung, nên LSTM bị ảnh hưởng nặng. CNN có kernel trượt theo cả hai chiều nên chịu dịch tốt hơn.

## 4. Cấu hình đề xuất

- **Chọn `cnn` · `w8-flatten-aug2`** (`--model cnn --augment 2`). Trong hai cấu hình đạt ngưỡng `val_acc` ở seed 0 (aug2 và bn), aug2 có `val_shift4` cao nhất (90.96 % so với 63.94 %). Việc chọn chỉ dựa trên tập val; tập test chỉ dùng để báo cáo.
- Kết quả qua ba seed (0, 1, 2):

| Config | val_acc | val_shift4 | test_acc | shift4_acc (test) | p95_ms |
|---|---:|---:|---:|---:|---:|
| cnn w8-flatten (gốc) | 98.12 ± 0.16 % | 60.35 ± 1.54 % | 98.45 ± 0.09 % | 62.95 ± 1.17 % | 0.276 |
| cnn w8-flatten-aug2 | 97.94 ± 0.12 % | 90.08 ± 0.78 % | 98.52 ± 0.06 % | 91.09 ± 0.59 % | 0.302 |

  Augmentation giảm `val_acc` 0.18 điểm, ít hơn độ lệch chuẩn giữa các seed, nên không kết luận được là kém hơn. Đổi lại, model chịu được ảnh dịch 4 pixel tốt hơn khoảng 28–30 điểm. Số tham số giữ nguyên, thời gian train và độ trễ dự đoán gần như không đổi. Trên test, `test_acc` của hai cấu hình gần như bằng nhau, nhưng `shift4_acc` tăng từ 62.95 % lên 91.09 %.
- **Rủi ro**: model chỉ được dạy chịu dịch tối đa ±2 pixel theo chiều ngang và dọc. Ảnh thật có thể bị xoay, phóng to/thu nhỏ, nét dày mỏng khác nhau hoặc nền không đen tuyệt đối (ảnh chụp giấy). Trên những biến đổi chưa đo này, độ chính xác có thể giảm mạnh mà val/test của MNIST không phát hiện được. Ngay với dịch 4 pixel, model vẫn sai khoảng 9 % ảnh.
