# Text2KG với mô hình Qwen3.5-2B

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

Mô hình nền mặc định là `Qwen/Qwen3.5-2B`. Đây là mô hình conditional-generation đa phương thức; pipeline chỉ dùng văn bản WebNLG. Loader chọn `AutoModelForMultimodalLM` cho Qwen3.5, còn các model causal-LM trước đó tiếp tục dùng `AutoModelForCausalLM`. Nếu tokenizer chưa có padding token, mã dùng EOS làm padding token.

Qwen3.5 dùng kiến trúc lai với các block full-attention xen kẽ linear-attention. Vì vậy LoRA nhắm cả projection attention thông thường (`q_proj`, `k_proj`, `v_proj`, `o_proj`) và projection linear-attention (`in_proj_qkv`, `in_proj_z`, `out_proj`). Mã chỉ chọn các module trong language model để tránh gắn LoRA vào vision tower. Xem [model card](https://huggingface.co/Qwen/Qwen3.5-2B) và [config.json](https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/config.json) để biết chi tiết kiến trúc.

Transformers main được dùng cho bước SFT/DPO thông qua Trainer và PEFT. Khi train, cấu hình tắt Hub kernels tùy chọn (`use_kernels: false`) để tránh lỗi Triton/FLA trên Kaggle; Qwen3.5 dùng đường tính PyTorch fallback. Phần sinh dự đoán/candidates chỉ chạy bằng vLLM; `predict.py` không gọi Transformers hoặc PyTorch `model.generate`. Cài dependency huấn luyện bằng `pip install -r requirements-qwen35.txt`, rồi cài vLLM nightly bằng `pip install -r requirements-qwen35-vllm.txt`. Model card Qwen3.5 yêu cầu vLLM từ nhánh mới và khuyến nghị chế độ text-only. Hướng dẫn cài đặt chính thức: [Qwen3.5 vLLM recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html).

Mỗi lượt suy luận đóng gói nội dung thành ba phần theo chat template của tokenizer:

1. **System:** hướng dẫn trích xuất triple theo dạng `subject | relation | object`, nối bằng dấu chấm phẩy và không bịa thông tin.
2. **User:** câu văn nguồn.
3. **Assistant:** chuỗi triple được sinh ra.

System prompt được định nghĩa trong [prompt.py](prompt.py). Khi SFT, loss chỉ áp dụng lên phần phản hồi assistant; token của system và user được gán nhãn `-100` để không đóng góp vào loss.

### SFT với LoRA

SFT tinh chỉnh mô hình nền trên các cặp `(câu văn, chuỗi triple tham chiếu)`. LoRA thêm các ma trận hạng thấp vào các projection language-model được chỉ định, trong khi phần lớn trọng số gốc của mô hình được giữ cố định. Cấu hình hiện tại dùng `r=8`, `alpha=16`, dropout `0.1` và không huấn luyện bias.

Thiết lập SFT mặc định trong [fine_tuning.yaml](../../../configs/fine_tuning.yaml):

| Tham số | Giá trị |
|---|---:|
| Epoch | 2 |
| Learning rate | 0.0001 |
| Batch size mỗi thiết bị | 2 |
| Gradient accumulation | 4 bước |
| Độ dài tối đa | 384 token |
| Precision | FP16 |
| Gradient checkpointing | Bật |
| Seed | 42 |

`max_length=384` áp dụng trên toàn chuỗi chat đã token hóa. Nếu prompt đã chiếm hết giới hạn thì pipeline báo lỗi; nếu phần hoàn chỉnh dài hơn giới hạn, phần cuối bị cắt. Pipeline ghi số mẫu bị cắt sau khi token hóa. Đo lại độ dài với tokenizer Qwen3.5 trước khi train; kết quả đo bằng tokenizer Qwen2.5 không áp dụng cho tokenizer mới.

### DPO trên adapter SFT

DPO tiếp tục tinh chỉnh adapter SFT bằng các cặp phản hồi được ưu tiên. Với cùng một prompt, `chosen` là phản hồi tốt hơn và `rejected` là phản hồi kém hơn. DPO cập nhật chính sách để tăng tương đối xác suất phản hồi được chọn so với phản hồi bị từ chối, có hệ số điều chỉnh `beta`. Cấu hình mới ghép loss sigmoid với loss SFT trên `chosen` để neo đầu ra vào đáp án tốt.

Cặp preference được xây dựng từ các ứng viên sinh bởi SFT. Mỗi ứng viên được chấm bằng F1 bộ ba so với nhãn tham chiếu. Nếu có ứng viên F1 bằng 1, ứng viên đầu tiên đạt điểm đó được chọn; nếu không, nhãn chuẩn được dùng làm `chosen`. Ứng viên có F1 thấp nhất được dùng làm `rejected`. Chỉ giữ cặp có chênh lệch F1 ít nhất `min_f1_gap=0.2`; cặp không hợp lệ hoặc không đạt ngưỡng bị loại. Dữ liệu cặp Qwen3.5 được ghi tại `data/dpo_dataset_qwen35/pairs/`.

DPO nạp lại mô hình nền cùng adapter SFT đã lưu, rồi tiếp tục huấn luyện adapter đó. Cấu hình hiện tại ở [dpo.yaml](../../../configs/dpo.yaml):

| Tham số | Giá trị |
|---|---:|
| Beta | 0.1 |
| Loss | Sigmoid + SFT (`chosen` weight 0.2) |
| Epoch | 1 |
| Learning rate | 0.000005 |
| Batch size mỗi thiết bị | 2 |
| Gradient accumulation | 4 bước |
| Độ dài tối đa | 1024 token |
| Precision | FP16 |
| Gradient clipping | 0.5 |
| Seed | 42 |

## 3. Phương pháp và quy trình thực nghiệm

Quy trình gồm các bước sau:

1. **Chuẩn bị dữ liệu SFT:** làm sạch câu và triple cho train, validation, test; lưu các split vào `data/processed/`.
2. **Huấn luyện SFT:** gắn LoRA vào Qwen, huấn luyện trên train và đánh giá loss trên validation sau mỗi epoch. Adapter cuối được lưu tại `outputs/Qwen3.5-2B-text2kg-lora/final_adapter_sft/`; checkpoint, tokenizer và log được lưu trong cùng cây thư mục đầu ra.
3. **Sinh ứng viên:** dùng adapter SFT với vLLM để sinh dự đoán. Sinh đánh giá thông thường dùng greedy decoding (`temperature=0`, tối đa 256 token). Sinh ứng viên DPO lấy 3 đầu ra mỗi prompt, dùng temperature `0.8` và `top_p=0.9` theo cấu hình.
4. **Tạo preference pairs:** so sánh các ứng viên với triple tham chiếu bằng F1, chọn `chosen`/`rejected` theo quy tắc ở trên và chia dữ liệu cặp cho huấn luyện cùng validation.
5. **Huấn luyện DPO:** khởi tạo từ adapter SFT và tối ưu trên các cặp train; đánh giá theo các cặp validation. Adapter sau DPO được lưu tại `outputs/Qwen3.5-2B-text2kg-lora/final_adapter_dpo/`.
6. **Đánh giá đầu ra:** sinh dự đoán trên test bằng từng adapter, phân tích chuỗi thành tập triple và tính các chỉ số.

Các script tại thư mục gốc cung cấp thứ tự chạy (giữ lại process train riêng; trước bước dự đoán, bảo đảm không còn model cũ chiếm GPU):

```bash
python scripts/download_assets.py
python scripts/prepare_data_sft.py
python scripts/run_train_sft.py
python scripts/run_predict.py
python scripts/prepare_data_dpo.py
python scripts/run_train_dpo.py
python scripts/run_predict_dpo.py
```

`run_evaluate.py --stage sft` và `run_evaluate.py --stage dpo` tính metrics từ các tệp dự đoán tương ứng. Với Qwen3.5, cài dependency theo [requirements-qwen35.txt](../../../requirements-qwen35.txt); mô hình và các bước train hiện cần CUDA theo cấu hình mặc định.

### Chỉ số đánh giá

Đầu ra được parse thành tập bộ ba, tách theo dấu `;` và dấu `|`. Một bộ ba được xem là đúng khi cả subject, relation và object cùng khớp sau khi bỏ khoảng trắng ở hai đầu trường; phép so khớp phân biệt chữ hoa chữ thường. Các bộ ba trùng lặp trong cùng một dự đoán được gộp do biểu diễn bằng tập hợp.

Với tổng số triple đúng `TP`, triple dự đoán `P` và triple tham chiếu `R`:

```text
Precision = TP / P
Recall    = TP / R
F1        = 2 × Precision × Recall / (Precision + Recall)
```

Khi mẫu số bằng 0, chỉ số tương ứng được tính là 0. `micro_*` là kết quả strict, phân biệt hoa thường và giữ nguyên underscore/nháy. Báo cáo thêm `normalized_micro_*` như một kiểm tra phụ sau khi chuẩn hóa Unicode, chữ hoa/thường, underscore và dấu nháy ở hai đầu trường; không dùng chỉ số phụ này thay strict score. Metrics cũng ghi số đoạn lỗi định dạng khi tách literal theo dấu chấm phẩy. Chi tiết parser và công thức nằm trong [evaluate.py](evaluate.py).

## 4. Kết quả thực nghiệm

## 5. Dàn ý báo cáo: Pretrained SFT và cải tiến DPO

Phần báo cáo này chỉ trình bày pipeline pretrained: SFT trên mô hình ngôn ngữ đã tiền huấn luyện và bước cải tiến bằng DPO. Không đưa phần cài đặt Transformer base vào phạm vi này. Chỉ điền số liệu từ lần chạy thực tế; phân biệt kết quả Qwen2.5 lịch sử ở trên với kết quả Qwen3.5 mới.

### I. Abstract

Tóm tắt bài toán Text-to-Triples, mô hình pretrained được chọn, cách tinh chỉnh SFT/LoRA, cải tiến DPO và kết quả chính. Nêu rõ tập đánh giá, chỉ số strict/normalized Micro F1 và mức thay đổi của DPO so với SFT khi đã có kết quả chạy mới.

### II. Introduction

- Bối cảnh xây dựng knowledge graph từ văn bản và mục tiêu chuyển câu thành các bộ ba subject–relation–object.
- Khó khăn của bài toán: nhận diện thực thể, chọn quan hệ, xử lý nhiều bộ ba, định dạng đầu ra và hạn chế hallucination.
- Lý do khảo sát mô hình pretrained và tối ưu preference sau SFT.

### III. Related Work

Tóm lược các hướng pretrained language model cho information extraction và knowledge graph construction; supervised fine-tuning bằng LoRA/PEFT; preference optimization, tập trung vào DPO. Chỉ giữ các công trình liên quan trực tiếp đến nhánh pretrained và cải tiến DPO.

### IV. Methodology

#### 4.1. Pretrained model và SFT

##### Lý do lựa chọn model

Trong thí nghiệm này, Qwen3.5-2B được chọn để khảo sát liệu một model pretrained mới hơn và có quy mô lớn hơn baseline Qwen2.5-1.5B có cải thiện chất lượng Text-to-Triples hay không. LoRA được dùng để tinh chỉnh số lượng tham số nhỏ hơn so với full fine-tuning, phù hợp với giới hạn tài nguyên GPU của Kaggle. Đây là giả thuyết thực nghiệm, không mặc định Qwen3.5 sẽ tốt hơn; cần so sánh hai model trên cùng split, metric, prompt và cấu hình đánh giá trước khi kết luận. Báo cáo cần ghi rõ phiên bản model thực sự chạy và lý do chọn dựa trên mục tiêu, năng lực GPU, khả năng tương thích thư viện và kết quả đo được.

Mô tả kiến trúc liên quan đến xử lý văn bản và cách chuyển bài toán thành sinh chuỗi có điều kiện. Trình bày system prompt, chat template, cách mask loss để chỉ học phần phản hồi, cấu hình LoRA và các module được tinh chỉnh.

#### 4.2. Cải tiến bằng DPO

Mô tả cách khởi tạo từ adapter SFT, objective DPO và vai trò của `beta`/loss SFT phụ trợ. Giải thích cách tạo `chosen`/`rejected`, cách chấm triple F1, ngưỡng chênh lệch và cách lọc cặp. Nếu báo cáo hard negative, nêu riêng quy tắc chọn candidate gần chosen; phân biệt rõ phần đã triển khai với phần mới đề xuất hoặc đang thử nghiệm. Báo cáo tỷ lệ chosen từ output model so với gold, phân bố F1 chosen/rejected, tỷ lệ rejected F1=0 và số cặp bị loại.

### V. Experiments & Results

#### 5.1. Thiết lập thực nghiệm

Nêu WebNLG và cách chia train/validation/test; tiền xử lý; model/tokenizer revision; GPU và số GPU; phiên bản thư viện; seed; độ dài chuỗi; LoRA; batch hiệu dụng; learning rate; epoch; gradient accumulation; cấu hình sinh candidates; cấu hình DPO. Ghi nhận mọi khác biệt giữa các lần chạy để đảm bảo so sánh công bằng.

#### 5.2. Kết quả định lượng

So sánh SFT và DPO trên cùng test split, cùng prompt, tokenizer, parser và decoding settings. Nếu thử nhiều model pretrained hoặc nhiều cách tạo pair, thêm các hàng tương ứng.

| Model / phương pháp | Strict Precision | Strict Recall | Strict Micro F1 | Normalized Micro F1 |
|---|---:|---:|---:|---:|
| Pretrained + SFT | — | — | — | — |
| Pretrained + SFT + DPO | — | — | — | — |

Vẽ biểu đồ train/eval loss từ log SFT và loss/reward/accuracy của DPO theo bước. Không điền số ước lượng vào bảng; ghi rõ checkpoint được chọn và tiêu chí chọn.

#### 5.3. Đánh giá định tính

Đưa một số ví dụ test gồm câu đầu vào, triple tham chiếu, đầu ra SFT và đầu ra DPO. Chọn ví dụ thể hiện cả trường hợp DPO cải thiện, không đổi và làm kết quả xấu đi; giải thích ngắn gọn từng trường hợp.

### VI. Discussion & Error Analysis

Phân tích các lỗi theo nhóm: thiếu/thừa triple, sai subject/object, sai relation, hallucination, nhiều triple hoặc relation chồng lấn, parse/format lỗi, khác biệt biểu diễn gây strict mismatch. So sánh các lỗi này giữa SFT và DPO; xem xét ảnh hưởng của chất lượng chosen/rejected, đặc biệt các cặp rejected F1=0 và hard negative. Thảo luận giới hạn của mô hình pretrained, dữ liệu WebNLG, metric exact-match và việc suy rộng kết quả.
