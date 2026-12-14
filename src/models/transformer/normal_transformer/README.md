# Transformer-base cho Text2KG

Baseline ghép `Encoder`, `Decoder` và `TransformerEmbedding` của repo. Mỗi stack có 6 lớp, chiều mô hình 512, 8 head, feed-forward 2048. Mô hình dùng vị trí sin/cos, ReLU, post-LayerNorm, dropout 0,1 và chung trọng số cho embedding nguồn, embedding đích và phép chiếu đầu ra.

## Kết quả baseline trên WebNLG tiếng Anh

Lượt chạy Colab `base-01` đạt **Micro F1 23,43% với beam 3** trên 1.779 văn bản test. Beam 3 sinh đúng toàn bộ tập triple ở 78 văn bản. Greedy đạt Micro F1 22,83% và đúng toàn bộ tập triple ở 77 văn bản.

Mô hình có **46.235.648 tham số**. Tokenizer BPE được học từ 35.426 mẫu train. Lượt chạy dùng 1.667 mẫu validation, seed 42, batch train 16, Adam với learning rate 0,0001 và giới hạn 512 vị trí. Cả hai chế độ giải mã dùng cùng checkpoint, cùng giới hạn 512 token sinh và cùng tập test. Colab hiển thị khoảng **54 phút huấn luyện** trên GPU CUDA và **7 phút cho cả hai lượt đánh giá**. Ảnh log chỉ xác nhận thiết bị CUDA. Tên GPU, dung lượng bộ nhớ và độ dài lớn nhất thực tế của từng split có thể tra trong các báo cáo JSON của lượt chạy.

### Loss và checkpoint

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 1 | 2,7112 | 0,9419 |
| 2 | 0,6536 | 0,3382 |
| 3 | 0,2881 | 0,2191 |
| 4 | 0,1814 | 0,1664 |
| 5 | 0,1356 | 0,1425 |
| 6 | 0,1084 | 0,1364 |
| 7 | 0,0924 | 0,1336 |
| 8 | 0,0798 | 0,1267 |
| 9 | 0,0710 | 0,1285 |
| **10** | **0,0640** | **0,1235** |

Epoch 10 có validation loss thấp nhất và được lưu vào `best.pt`. **Test loss là 5,7705** ở cả hai lượt đánh giá. Loss được tính bằng teacher forcing trên cùng checkpoint và nhãn chuẩn. Các chỉ số bên dưới được tính từ triple do mô hình tự sinh.

### Đánh giá full triple trên toàn bộ test

| Cách giải mã | Micro Precision | Micro Recall | Micro F1 | Macro F1 theo văn bản | Exact-set Accuracy | Văn bản có lỗi parse |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 22,50% | 23,16% | 22,83% | 19,05% | 4,33% (77) | 2,30% (41) |
| Beam 3 | 23,28% | 23,59% | 23,43% | 19,51% | 4,38% (78) | 0,39% (7) |

Beam 3 giảm số văn bản có lỗi parse từ 41 xuống 7. Mức tăng Micro F1 là 0,61 điểm phần trăm, tính từ số liệu trước khi làm tròn. Với beam 3, 99,61% đầu ra parse thành công nhưng chỉ 23,28% triple dự đoán khớp cả subject, predicate và object.

### Kết quả greedy theo số triple tham chiếu

| Triple/văn bản | Văn bản | Micro Precision | Micro Recall | Micro F1 | Macro F1 | Exact-set Accuracy | Lỗi parse |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 369 | 1,97% | 2,44% | 2,18% | 2,44% | 2,44% | 1,90% |
| 2 | 349 | 18,16% | 22,06% | 19,92% | 21,29% | 12,03% | 2,01% |
| ≥3 | 1.061 | 25,41% | 25,00% | 25,20% | 24,10% | 2,45% | 2,54% |

### Kết quả greedy theo domain

| Domain | Văn bản test | Micro F1 | Domain | Văn bản test | Micro F1 |
|---|---:|---:|---|---:|---:|
| Airport | 95 | 27,00% | Food | 46 | 57,14% |
| Artist | 109 | 17,99% | MeanOfTransportation | 58 | 39,86% |
| Astronaut | 82 | 52,09% | Monument | 46 | 69,06% |
| Athlete | 50 | 37,58% | MusicalWork | 290 | 0,35% |
| Building | 46 | 58,29% | Politician | 29 | 55,24% |
| CelestialBody | 49 | 0,00% | Scientist | 259 | 1,05% |
| City | 83 | 0,00% | SportsTeam | 44 | 59,03% |
| ComicsCharacter | 30 | 66,03% | University | 90 | 40,74% |
| Company | 66 | 62,86% | WrittenWork | 43 | 4,88% |
| Film | 264 | 0,00% | | | |

### Chênh lệch giữa validation và test

Đối chiếu với dữ liệu train cho thấy **4.802/4.841 lượt triple validation (99,19%)** đã xuất hiện trong train, so với **2.065/5.639 lượt triple test (36,62%)**. Mỗi triple chỉ được đếm một lần trong mỗi văn bản. Ở mức toàn bộ tập triple, 14/1.667 văn bản validation và 0/1.779 văn bản test có tập triple trùng với một mẫu train. Validation vì vậy chủ yếu đo khả năng tái tạo các sự kiện quen thuộc trong những tổ hợp khác.

| So với dữ liệu train | Validation | Test |
|---|---:|---:|
| Lượt triple tham chiếu đã xuất hiện trong train | **4.802/4.841 (99,19%)** | **2.065/5.639 (36,62%)** |
| Văn bản có toàn bộ tập triple trùng một tập trong train | 14/1.667 | 0/1.779 |
| Văn bản thuộc domain chưa xuất hiện trong train | 0 | **813/1.779 (45,70%)** |

Ba domain chỉ xuất hiện ở test là Film, MusicalWork và Scientist, chiếm **813/1.779 văn bản (45,70%)**. Cả ba có Micro F1 greedy từ 0% đến 1,05%. Hai domain đã có trong train là City và CelestialBody cũng đạt 0%, cho thấy ngay trong domain quen thuộc vẫn có trường hợp mô hình không khớp được triple nào.

Trong nhóm một triple, **241/369 văn bản** thuộc ba domain mới và chỉ **14/369** có triple đã thấy trong train. Do đó, khi diễn giải Micro F1 2,18% của nhóm này, cần xét cả domain và mức độ quen thuộc của sự kiện. Bảng theo số lượng triple chưa tách riêng ảnh hưởng của độ phức tạp văn bản.

## Chạy trên Colab

Chọn runtime GPU, tải repo lên Colab và chuyển thư mục làm việc đến nơi chứa `src/`. Đặt ba tệp WebNLG `train.jsonl`, `validation.jsonl`, `test.jsonl` của máy local vào `data/raw/`. Có thể chỉ định vị trí khác bằng `--raw-dir`. Các lệnh dưới đây chạy trong ô notebook.

```python
%cd /content/Build-and-Improvements-Text2KG
%pip install -q tokenizers datasets psutil
```

Nếu chưa có dữ liệu, chạy ô sau tại thư mục gốc để tải riêng các split WebNLG theo cấu hình của repo.

```python
from src.data.loading import download_dataset
from src.utils.config import load_config

download_dataset(load_config("configs/download.yaml")["dataset"])
```

```python
!python -m src.models.transformer.normal_transformer.train --run-dir data/normal_transformer/base-01
!python -m src.models.transformer.normal_transformer.eval --checkpoint data/normal_transformer/base-01/best.pt --beam-size 1
!python -m src.models.transformer.normal_transformer.eval --checkpoint data/normal_transformer/base-01/best.pt --beam-size 3
```

`--run-dir` là thư mục mới cho mỗi lượt train. Có thể đặt đường dẫn này trên Google Drive đã mount để giữ checkpoint sau khi runtime kết thúc. Mặc định train 10 epoch, batch 16, seed 42, Adam với learning rate cố định 0,0001 và cross-entropy tính trung bình trên các token đích khác PAD. Validation chạy sau mỗi epoch. Hai lệnh eval đều nạp checkpoint có validation loss thấp nhất và chấm toàn bộ test.

## Dữ liệu và kết quả

Mỗi dòng thô đi qua cùng hàm `prepare_webnlg_example` trong `src/data/prepare_sft.py`. Câu ở trường `target` làm đầu vào, danh sách ở trường `input` làm nhãn theo định dạng `subject | predicate | object ; subject | predicate | object`. Trường `category` xác định domain. Byte-level BPE dùng cả hai phía của riêng tập train, với kích thước từ vựng yêu cầu 4.096. `Text2KGDataset` kiểm tra giới hạn 512 vị trí, bao gồm BOS/EOS ở nguồn và EOS ở nhãn đích. Mẫu vượt giới hạn gây lỗi kèm chỉ số mẫu và số vị trí cần có.

| Tệp trong thư mục chạy | Nội dung |
|---|---|
| `best.pt`, `tokenizer.json` | Trọng số tốt nhất, cấu hình và tokenizer đã học. Checkpoint cũng chứa bản sao tokenizer để eval độc lập. |
| `training.json` | Loss từng epoch, epoch tốt nhất, seed, số tham số, độ dài lớn nhất quan sát được, thời gian và phần cứng train. |
| `test-greedy-max512.json`, `test-beam3-max512.json` | Test loss, phương pháp và giới hạn sinh, phần cứng eval, thời gian sinh, tổng thời gian và các nhóm chỉ số. |
| `*-predictions.jsonl` | ID, domain, câu nguồn, nhãn và dự đoán của từng văn bản. |

Greedy dùng beam size 1. Beam search xếp hạng theo tổng log xác suất, dừng tại EOS hoặc giới hạn `--max-new-tokens` (mặc định 512). Cả hai dùng KV cache của decoder trong repo.

Bộ chấm dùng `compute_kg_metrics` chung. Mỗi văn bản được chuyển thành hai tập bộ ba có phân biệt hoa thường và bỏ khoảng trắng ở hai đầu từng trường. Micro P/R/F1 cộng số triple đúng, dự đoán và tham chiếu trên toàn tập. Macro F1 lấy trung bình F1 từng văn bản. Exact-set Accuracy so sánh hai tập sau khi parse. Một đầu ra rỗng hoặc có ít nhất một đoạn sai định dạng được tính vào tỷ lệ lỗi parse. Các triple hợp lệ còn lại vẫn được chấm. Báo cáo có toàn bộ chỉ số cho từng domain và từng nhóm 1, 2, ≥3 triple tham chiếu sau khi bỏ trùng.
