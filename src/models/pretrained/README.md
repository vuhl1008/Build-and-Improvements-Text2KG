# Text2KG với mô hình Qwen2.5-1.5B-Instruct

Tài liệu mô tả bài toán trích xuất bộ ba tri thức từ văn bản bằng mô hình ngôn ngữ đã tiền huấn luyện. Phương pháp hiện thực trong repo gồm supervised fine-tuning (SFT) bằng LoRA và giai đoạn tối ưu preference bằng Direct Preference Optimization (DPO). Phần kết quả thực nghiệm sẽ được bổ sung sau khi hoàn tất các lượt chạy.

## 1. Bài toán

Cho văn bản đầu vào bằng tiếng Anh, mô hình sinh ra một hoặc nhiều bộ ba tri thức có dạng:

```text
subject | relation | object
```

Nhiều bộ ba trong cùng văn bản được nối bằng dấu chấm phẩy:

```text
subject_1 | relation_1 | object_1 ; subject_2 | relation_2 | object_2
```

Ví dụ:

| Văn bản đầu vào | Đầu ra mong muốn |
|---|---|
| `The leader of Aarhus is Jacob Bundsgaard.` | `Aarhus \| leader \| Jacob_Bundsgaard` |

Đây là bài toán sinh chuỗi có điều kiện: mô hình nhận văn bản nguồn cùng chỉ dẫn định dạng, sau đó lần lượt dự đoán các token của chuỗi bộ ba. Mục tiêu đầu ra cần bảo toàn nội dung quan hệ trong câu, tuân theo định dạng đã quy ước và không tự thêm thông tin không được câu hỗ trợ.

### Dữ liệu

Repo sử dụng WebNLG. Dữ liệu thô lưu các bộ ba trong trường `input` và câu diễn đạt trong trường `target`. Hàm `prepare_webnlg_example()` đảo chiều dữ liệu cho Text2KG: câu được làm sạch trở thành đầu vào, còn danh sách bộ ba được làm sạch và nối bằng ` ; ` thành nhãn. Các split được đọc từ `data/raw/{train,validation,test}.jsonl` và bản chuẩn bị được lưu trong `data/processed/`.

Mỗi ví dụ sau tiền xử lý có hai trường:

| Trường | Nội dung |
|---|---|
| `input` | Câu văn dùng làm đầu vào mô hình. |
| `target` | Chuỗi bộ ba tham chiếu theo định dạng quy ước. |

Xem [prepare_sft.py](../../data/prepare_sft.py) và [cleaning.py](../../data/cleaning.py) để biết chi tiết tiền xử lý.

## 2. Mô hình

### Mô hình nền

Mô hình nền là `Qwen/Qwen2.5-1.5B-Instruct`, một causal language model có khả năng xử lý hội thoại theo chat template. Cấu hình tải trọng số ở `float16` và yêu cầu CUDA. Nếu tokenizer chưa có padding token, mã dùng EOS làm padding token.

Mô hình dùng kiến trúc decoder-only thuộc họ Qwen2.5. Các thông số dưới đây lấy từ [config.json của model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json); phiên bản thực tế được tải theo `revision: main` trong cấu hình repo.

| Thông số kiến trúc | Giá trị |
|---|---:|
| Số lượng tham số | ~1.54B (1.31B non-embedding) |
| Số block Transformer decoder | 28 |
| Kích thước hidden (`hidden_size`) | 1.536 |
| Attention head truy vấn (`num_attention_heads`) | 12 |
| Attention head key/value (`num_key_value_heads`) | 2 |
| Kích thước trung gian MLP (`intermediate_size`) | 8.960 |
| Hàm kích hoạt MLP | SiLU / SwiGLU |
| Chuẩn hóa | RMSNorm |
| Mã hóa vị trí | RoPE, `rope_theta=1.000.000` |
| Kích thước từ vựng (`vocab_size`) | 151.936 |
| Độ dài vị trí tối đa theo config model | 32.768 token |

Với 12 query head và 2 key/value head, attention dùng Grouped-Query Attention (GQA). Độ dài tối đa ở trên là giới hạn kiến trúc theo config nền; pipeline SFT của repo đặt giới hạn chuỗi chat thấp hơn là 384 token, còn DPO đặt 1.024 token.

Mỗi lượt suy luận đóng gói nội dung thành ba phần theo chat template của tokenizer:

1. **System:** hướng dẫn trích xuất triple theo dạng `subject | relation | object`, nối bằng dấu chấm phẩy và không bịa thông tin.
2. **User:** câu văn nguồn.
3. **Assistant:** chuỗi triple được sinh ra.

System prompt được định nghĩa trong [prompt.py](prompt.py). Khi SFT, loss chỉ áp dụng lên phần phản hồi assistant; token của system và user được gán nhãn `-100` để không đóng góp vào loss.

### SFT với LoRA

SFT tinh chỉnh mô hình nền trên các cặp `(câu văn, chuỗi triple tham chiếu)`. LoRA thêm các ma trận hạng thấp vào các projection attention được chỉ định, trong khi phần lớn trọng số gốc của mô hình được giữ cố định. Cấu hình hiện tại nhắm vào `q_proj`, `k_proj`, `v_proj`, `o_proj`, với `r=8`, `alpha=16`, dropout `0.1` và không huấn luyện bias.

Thiết lập SFT mặc định trong [fine_tuning.yaml](../../../configs/fine_tuning.yaml):

| Tham số | Giá trị |
|---|---:|
| Epoch | 2 |
| Learning rate | 0.0001 |
| Batch size mỗi thiết bị | 4 |
| Gradient accumulation | 4 bước |
| Độ dài tối đa | 384 token |
| Precision | FP16 |
| Gradient checkpointing | Bật |
| Seed | 42 |

`max_length=384` áp dụng trên toàn chuỗi chat đã token hóa. Nếu prompt đã chiếm hết giới hạn thì pipeline báo lỗi; nếu phần hoàn chỉnh dài hơn giới hạn, phần cuối bị cắt. Vì vậy cần kiểm tra log và độ dài dữ liệu khi báo cáo thực nghiệm.

### DPO trên adapter SFT

DPO tiếp tục tinh chỉnh adapter SFT bằng các cặp phản hồi được ưu tiên. Với cùng một prompt, `chosen` là phản hồi tốt hơn và `rejected` là phản hồi kém hơn. DPO cập nhật chính sách để tăng tương đối xác suất phản hồi được chọn so với phản hồi bị từ chối, có hệ số điều chỉnh `beta`; repo dùng loss sigmoid.

Cặp preference được xây dựng từ các ứng viên sinh bởi SFT. Mỗi ứng viên được chấm bằng F1 bộ ba so với nhãn tham chiếu. Nếu có ứng viên F1 bằng 1, ứng viên đầu tiên đạt điểm đó được chọn; nếu không, nhãn chuẩn được dùng làm `chosen`. Ứng viên có F1 thấp nhất được dùng làm `rejected`. Chỉ giữ cặp có chênh lệch F1 ít nhất `min_f1_gap=0.2`; cặp không hợp lệ hoặc không đạt ngưỡng bị loại. Dữ liệu cặp được ghi tại `data/dpo_dataset/pairs/`.

DPO nạp lại mô hình nền cùng adapter SFT đã lưu, rồi tiếp tục huấn luyện adapter đó. Cấu hình hiện tại ở [dpo.yaml](../../../configs/dpo.yaml):

| Tham số | Giá trị |
|---|---:|
| Beta | 0.1 |
| Loss | Sigmoid |
| Epoch | 2 |
| Learning rate | 0.00001 |
| Batch size mỗi thiết bị | 4 |
| Gradient accumulation | 4 bước |
| Độ dài tối đa | 1024 token |
| Precision | FP16 |
| Seed | 42 |

## 3. Phương pháp và quy trình thực nghiệm

Quy trình gồm các bước sau:

1. **Chuẩn bị dữ liệu SFT:** làm sạch câu và triple cho train, validation, test; lưu các split vào `data/processed/`.
2. **Huấn luyện SFT:** gắn LoRA vào Qwen, huấn luyện trên train và đánh giá loss trên validation sau mỗi epoch. Adapter cuối được lưu tại `outputs/Qwen-text2kg-lora/final_adapter_sft/`; checkpoint, tokenizer và log được lưu trong cùng cây thư mục đầu ra.
3. **Sinh ứng viên:** dùng adapter SFT để sinh dự đoán. Sinh đánh giá thông thường dùng greedy decoding (`temperature=0`, tối đa 256 token). Sinh ứng viên DPO lấy 3 đầu ra mỗi prompt, dùng temperature `0.8` và `top_p=0.9` theo cấu hình.
4. **Tạo preference pairs:** so sánh các ứng viên với triple tham chiếu bằng F1, chọn `chosen`/`rejected` theo quy tắc ở trên và chia dữ liệu cặp cho huấn luyện cùng validation.
5. **Huấn luyện DPO:** khởi tạo từ adapter SFT và tối ưu trên các cặp train; đánh giá theo các cặp validation. Adapter sau DPO được lưu tại `outputs/Qwen-text2kg-lora/final_adapter_dpo/`.
6. **Đánh giá đầu ra:** sinh dự đoán trên test bằng từng adapter, phân tích chuỗi thành tập triple và tính các chỉ số. Phần số liệu, bảng và phân tích kết quả sẽ được bổ sung sau.

Các script tại thư mục gốc cung cấp thứ tự chạy:

```bash
python scripts/download_assets.py
python scripts/prepare_data_sft.py
python scripts/run_train_sft.py
python scripts/run_predict.py
python scripts/prepare_data_dpo.py
python scripts/run_train_dpo.py
python scripts/run_predict_dpo.py
```

`run_evaluate.py --stage sft` và `run_evaluate.py --stage dpo` tính metrics từ các tệp dự đoán tương ứng. Cài dependency theo [requirements.txt](../../../requirements.txt); mô hình và các bước train hiện cần CUDA theo cấu hình mặc định.

### Chỉ số đánh giá

Đầu ra được parse thành tập bộ ba, tách theo dấu `;` và dấu `|`. Một bộ ba được xem là đúng khi cả subject, relation và object cùng khớp sau khi bỏ khoảng trắng ở hai đầu trường; phép so khớp phân biệt chữ hoa chữ thường. Các bộ ba trùng lặp trong cùng một dự đoán được gộp do biểu diễn bằng tập hợp.

Với tổng số triple đúng `TP`, triple dự đoán `P` và triple tham chiếu `R`:

```text
Precision = TP / P
Recall    = TP / R
F1        = 2 × Precision × Recall / (Precision + Recall)
```

Khi mẫu số bằng 0, chỉ số tương ứng được tính là 0. Bộ chấm hiện báo cáo Micro Precision, Micro Recall và Micro F1 trên toàn bộ triple. Chi tiết parser và công thức nằm trong [evaluate.py](evaluate.py).

## 4. Kết quả thực nghiệm

> **Sẽ được bổ sung.** Chưa điền số liệu ở phiên bản tài liệu này.

Phần này sẽ được cập nhật sau khi có kết quả hoàn chỉnh, gồm cấu hình và môi trường chạy, thống kê dữ liệu, loss SFT/DPO, metrics trên test, so sánh SFT với DPO và phân tích lỗi/giới hạn.
