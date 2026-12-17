# Transformer-base cho Text2KG

Baseline ghép `Encoder`, `Decoder` và `TransformerEmbedding` của repo. Mỗi stack có 6 lớp, chiều mô hình 512, 8 head, feed-forward 2048. Mô hình dùng vị trí sin/cos, ReLU, post-LayerNorm, dropout 0,1 và chung trọng số cho embedding nguồn, embedding đích và phép chiếu đầu ra.

## Kết quả baseline trên WebNLG tiếng Anh

Lượt chạy Colab `base-01` đạt **Micro F1 23,43% với beam 3** trên 1.779 văn bản test. Beam 3 sinh đúng toàn bộ tập triple ở 78 văn bản. Greedy đạt Micro F1 22,83% và đúng toàn bộ tập triple ở 77 văn bản.

Mô hình có **46.235.648 tham số**. Tokenizer BPE được học từ 35.426 mẫu train. Lượt chạy dùng 1.667 mẫu validation, seed 42, batch train 16, Adam với learning rate 0,0001 và giới hạn 512 vị trí. Cả hai chế độ giải mã dùng cùng checkpoint, batch 8, giới hạn 512 token sinh và cùng tập test.

Trên GPU **Tesla T4**, tổng thời gian chạy là **1 giờ 1 phút 27 giây**, gồm 54 phút 18 giây huấn luyện và 7 phút 9 giây cho hai lượt đánh giá. Các mốc này được làm tròn từ `elapsed_seconds` trong [báo cáo huấn luyện](best/run-01/training.json) và hai báo cáo test bên dưới.

### Loss và checkpoint

| Epoch | Train loss | Validation loss | Thời gian chạy (giây) |
|---:|---:|---:|---:|
| 1 | 2,7112 | 0,9419 | 319,77 |
| 2 | 0,6536 | 0,3382 | 325,17 |
| 3 | 0,2881 | 0,2191 | 324,50 |
| 4 | 0,1814 | 0,1664 | 324,09 |
| 5 | 0,1356 | 0,1425 | 324,22 |
| 6 | 0,1084 | 0,1364 | 323,06 |
| 7 | 0,0924 | 0,1336 | 322,91 |
| 8 | 0,0798 | 0,1267 | 322,94 |
| 9 | 0,0710 | 0,1285 | 323,71 |
| **10** | **0,0640** | **0,1235** | **321,04** |

Mười epoch mất 3.231,40 giây, gồm cả validation và lưu checkpoint. Tổng thời gian huấn luyện là **3.257,82 giây** khi tính thêm thời gian chuẩn bị và các bước ngoài vòng đo từng epoch.

### Số token dùng để tính loss

| Tập | Số mẫu mỗi lượt | Token nguồn mỗi lượt | Token nhãn mỗi lượt | Số lượt | Tổng token nhãn |
|---|---:|---:|---:|---:|---:|
| Train | 35.426 | 1.156.081 | 1.465.189 | 10 | 14.651.890 |
| Validation | 1.667 | 54.538 | 68.587 | 10 | 685.870 |
| Test | 1.779 | 77.975 | 112.137 | 2 | 224.274 |

Số token được đếm bằng [tokenizer của lượt chạy](best/run-01/tokenizer.json) theo [cách tạo dữ liệu](../dataset.py). Nguồn gồm BOS và EOS. Nhãn gồm EOS, loại BOS và PAD. Mỗi lượt đánh giá test đều tính lại loss trên cùng bộ nhãn.

Epoch 10 có validation loss thấp nhất và được lưu vào `best.pt`. **Test loss là 5,7705** ở cả hai lượt đánh giá. Loss được tính bằng teacher forcing trên cùng checkpoint và nhãn chuẩn. Các chỉ số bên dưới được tính từ triple do mô hình tự sinh.

### Đánh giá full triple trên toàn bộ test

| Cách giải mã | Micro Precision | Micro Recall | Micro F1 | Macro F1 theo văn bản | Exact-set Accuracy | Văn bản có lỗi parse | Thời gian chạy (giây) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Greedy](best/run-01/test-greedy-max512.json) | 22,50% | 23,16% | 22,83% | 19,05% | 4,33% (77) | 2,30% (41) | 204,50 |
| [Beam 3](best/run-01/test-beam3-max512.json) | 23,28% | 23,59% | 23,43% | 19,51% | 4,38% (78) | 0,39% (7) | 224,64 |

Beam 3 giảm số văn bản có lỗi parse từ 41 xuống 7. Mức tăng Micro F1 là 0,61 điểm phần trăm, tính từ số liệu trước khi làm tròn. Với beam 3, 99,61% đầu ra parse thành công nhưng chỉ 23,28% triple dự đoán khớp cả subject, predicate và object.

### Thời gian giải mã và token đầu ra

| Cách giải mã | Giải mã (giây) | ms/mẫu | Token đầu ra | Token/mẫu | Token/giây |
|---|---:|---:|---:|---:|---:|
| [Greedy](best/run-01/test-greedy-max512-predictions.jsonl) | 193,92 | 109,01 | 89.861 | 50,51 | 463,39 |
| [Beam 3](best/run-01/test-beam3-max512-predictions.jsonl) | 213,36 | 119,93 | 87.680 | 49,29 | 410,95 |
| **Cả hai lượt** | **407,28** | **114,47** | **177.541** | **49,90** | **435,92** |

Hai lượt đánh giá mất **429,13 giây**, trong đó **407,28 giây** dành cho giải mã (`decode_seconds`). Tốc độ tính trên thời gian giải mã. Dòng tổng tính trên 3.558 dự đoán.

Các tệp JSONL chỉ lưu văn bản. Số token đầu ra được đếm bằng cách mã hóa lại trường `prediction` bằng tokenizer BPE của lượt chạy, bỏ BOS và EOS, chỉ tính kết quả cuối cùng của mỗi mẫu. Số này có thể khác số ID mô hình đã sinh khi BPE tách lại chuỗi.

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
