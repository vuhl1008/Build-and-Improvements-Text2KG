# Text2KG với mô hình pretrained Qwen3.5-2B

Tài liệu này mô tả nhánh **pretrained model** của dự án: supervised fine-tuning (SFT) Qwen3.5-2B bằng LoRA và cải tiến suy luận self-consistency. Kiến trúc Transformer tự cài đặt từ đầu được trình bày riêng trong [README Transformer](../transformer/README.md).

## Bài toán và dữ liệu

Đầu vào là câu hoặc đoạn văn tiếng Anh; đầu ra là một hay nhiều bộ ba tri thức theo dạng:

```text
subject | relation | object
```

Nhiều bộ ba được nối bằng ` ; `. Ví dụ:

```text
The leader of Aarhus is Jacob Bundsgaard.
→ Aarhus | leader | Jacob_Bundsgaard
```

Dự án dùng WebNLG. Dữ liệu thô có danh sách triple trong `input` và câu diễn đạt trong `target`; bước chuẩn bị đảo chiều thành câu làm đầu vào và chuỗi triple làm nhãn. Các split sau tiền xử lý gồm 35.426 mẫu train, 1.667 validation và 1.779 test. Mã làm sạch và chuyển đổi nằm trong [prepare_sft.py](../../data/prepare_sft.py) và [cleaning.py](../../data/cleaning.py).

## IV. Methodology

### 4.1. Mô hình pretrained được chọn

Thí nghiệm dùng `Qwen/Qwen3.5-2B`, một mô hình instruction-tuned có khả năng sinh văn bản theo điều kiện. Model có khoảng 2 tỷ tham số, 24 decoder layer, hidden dimension 2.048 và FFN intermediate dimension 6.144. Cấu trúc decoder lai gồm sáu nhóm, mỗi nhóm có ba layer Gated DeltaNet (linear attention) rồi một layer Gated Attention (full attention). Pipeline này chỉ dùng text backbone; dữ liệu WebNLG không có ảnh hoặc video.

Qwen3.5-2B được chọn để khảo sát chất lượng Text-to-Triples trong giới hạn GPU của Kaggle. LoRA giúp cập nhật một phần nhỏ tham số thay vì fine-tune toàn bộ mô hình. Đây là lựa chọn theo giới hạn tài nguyên và mục tiêu thực nghiệm, không hàm ý model này chắc chắn tốt hơn mọi baseline. Thông tin kiến trúc lấy từ [model card Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) và [tài liệu Qwen3.5 của Transformers](https://huggingface.co/docs/transformers/main/model_doc/qwen3_5).

Luồng xử lý của nhánh pretrained:

```mermaid
flowchart LR
    A[Text nguồn] --> B[System prompt + chat template]
    B --> C[Tokenizer và token embedding]
    C --> D[Decoder Qwen3.5: 3 DeltaNet + 1 full attention, lặp 6 nhóm]
    D --> E[LM head và xác suất token tiếp theo]
    E --> F[Sinh autoregressive các triple]
```

Ở layer full attention, phép attention nhân quả có dạng:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V,
$$

trong đó $M$ chặn các vị trí tương lai. Các layer Gated DeltaNet duy trì trạng thái tuyến tính theo chuỗi thay vì tính attention đầy đủ trên mọi cặp token. Mô hình pretrained được dùng như kiến trúc có sẵn; nhóm không tự cài đặt lại các layer này.

### 4.2. Supervised fine-tuning bằng LoRA

System prompt yêu cầu trích xuất triple, giữ định dạng `subject | relation | object`, phân tách bằng dấu chấm phẩy và không thêm fact ngoài văn bản. Prompt khi train và inference dùng chung nội dung trong [prompt.py](prompt.py) cùng chat template của tokenizer.

SFT tối thiểu hóa cross-entropy trên token phản hồi của assistant. Các token thuộc system và user được gán nhãn `-100`, nên không đóng góp vào loss:

$$
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{N}\sum_{t\in\text{assistant}}\log p_\theta(y_t\mid x,y_{<t}).
$$

Với trọng số gốc $W_0$, LoRA thêm cập nhật hạng thấp:

$$
W=W_0+\frac{\alpha}{r}BA,
$$

trong đó $r$ là rank và $\alpha$ là hệ số scale. Cấu hình dùng `r=8`, `alpha=16`, dropout `0.1`, không train bias. Adapter chỉ gắn vào các projection trong language model: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`; vision tower không được fine-tune.

### 4.3. Cải tiến suy luận: self-consistency

Greedy decoding chỉ sinh một chuỗi cho mỗi input. Self-consistency lấy nhiều lần sinh sampling để tạo candidate; sau đó chuẩn hóa thành tập triple và giữ triple xuất hiện ở ít nhất $k$ candidate. Trong lần chạy được báo cáo, cấu hình là 5 candidate mỗi input, temperature `0.7`, top-p `0.9`, và `k=3`:

$$
\hat{T}(x)=\{t:\operatorname{count}(t, C_1,\ldots,C_5)\geq 3\}.
$$

Cách này không cập nhật trọng số model. Lý do thử nghiệm là các triple bịa hoặc không ổn định thường xuất hiện rời rạc, còn triple đúng có thể được nhiều lần sinh độc lập nhắc lại. Đổi lại, voting có thể loại cả triple đúng nếu chúng không xuất hiện đủ số lần, làm giảm recall. Ngưỡng `k` được chọn trên validation rồi cố định trước khi chạy test.

## V. Experiments & Results

### 5.1. Thiết lập thực nghiệm

| Thành phần | Thiết lập |
|---|---|
| Dataset | WebNLG; train 35.426, validation 1.667, test 1.779 |
| Base model | `Qwen/Qwen3.5-2B` |
| Fine-tuning | SFT với PEFT LoRA |
| Epoch | 2 |
| Learning rate | `1e-4` |
| Batch mỗi thiết bị | 2 |
| Gradient accumulation | 4 |
| Parallel factor | 2; effective global batch = 16 |
| Max sequence length | 384 token |
| Precision / memory | FP16, gradient checkpointing |
| Seed | 42 |
| SFT optimizer steps | 4.430 |
| Inference baseline | vLLM greedy, temperature 0, tối đa 256 token |
| Self-consistency | 5 candidate, temperature 0.7, top-p 0.9, vote threshold `k=3` |

Cấu hình SFT nằm trong [fine_tuning.yaml](../../../configs/fine_tuning.yaml). Qwen3.5 cần phiên bản Transformers mới; sinh dự đoán dùng vLLM. Quy trình chạy nằm trong `scripts/prepare_data_sft.py`, `scripts/run_train_sft.py`, `scripts/run_predict.py` và `scripts/run_evaluate.py`. Log và prediction được lưu dưới `outputs/`.

### 5.2. Loss trong quá trình SFT

Training log ghi train loss mỗi 10 bước và validation loss sau mỗi epoch. Validation loss giảm từ `0.06275` ở epoch 1 xuống `0.04740` ở epoch 2. Train loss tổng hợp của Trainer là `0.07653`; thời gian train ghi trong log là khoảng 10.539 giây. Đường train dao động theo từng log batch, vì vậy nên đọc xu hướng tổng thể cùng validation loss.

![Train loss và validation loss của Qwen3.5-2B LoRA SFT](figures/sft_loss_curve.svg)

Nguồn hình: [training_log.jsonl](../../../outputs/Qwen3.5-2B-text2kg-lora/logs_sft/training_log.jsonl). Hình được dựng từ log của lần train có 4.430 bước.

### 5.3. Kết quả định lượng trên test

Bảng so sánh greedy và self-consistency dùng cùng 1.779 mẫu test. Strict metrics là exact-match cả subject, relation và object; normalized metrics chỉ dùng để tham khảo ảnh hưởng của khác biệt cách viết.

| Phương pháp | TP / số triple dự đoán | Strict Precision | Strict Recall | Strict Micro F1 | Normalized Precision | Normalized Recall | Normalized Micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B SFT + greedy | 2.788 / 5.997 | 0.4649 | 0.4944 | 0.4792 | 0.4856 | 0.5162 | 0.5004 |
| Qwen3.5-2B SFT + self-consistency (`k=3`) | 2.598 / 3.997 | **0.6500** | 0.4607 | **0.5392** | **0.6710** | 0.4756 | **0.5567** |

Self-consistency tăng strict precision **18,51 điểm phần trăm** và strict F1 **6,00 điểm phần trăm** so với greedy; strict recall giảm **3,37 điểm phần trăm**. Relative strict F1 tăng khoảng 12,5%. Voting giảm số triple dự đoán 2.000; trong số đó có cả false positive lẫn 190 true positive. Kết quả cho thấy phương pháp cải thiện precision và F1 đáng kể trong lần chạy này, với đánh đổi recall vừa phải.

| Chỉ số phụ | Greedy | Self-consistency `k=3` |
|---|---:|---:|
| Segment lỗi theo literal semicolon split | 14 | 0 |
| Normalized F1 | 0.5004 | 0.5567 |

Số segment lỗi là kiểm tra format bổ sung của evaluator, không chứng minh mọi đầu ra đều hợp lệ theo ngữ nghĩa. Self-consistency cần sinh 5 candidate mỗi input nên tốn compute hơn greedy.

### 5.4. Đánh giá định tính

Các ví dụ dưới đây lấy từ prediction thực tế của SFT trên test. Chúng cho thấy cả trường hợp chính xác, sai relation và khó khăn khi cần nhiều triple.

| Input | Gold | SFT prediction | Nhận xét |
|---|---|---|---|
| `Nie Haisheng, born on October 13, 1964, worked as a fighter pilot.` | `Nie_Haisheng | birthDate | 1964-10-13 ; Nie_Haisheng | occupation | Fighter_pilot` | `Nie_Haisheng | birthDate | 1964-10-13 ; Nie_Haisheng | occupation | Fighter_pilot` | Trích xuất chính xác cả hai triple. |
| `MotorSport Vision is located in the city of Fawkham.` | `MotorSport_Vision | city | Fawkham` | `MotorSport_Vision | location | Fawkham` | Subject và object đúng nhưng relation sai; strict evaluator tính là mismatch. |
| `Ciudad Ayala is a city with population density and population of 1604 and 1777539 respectively, where the leader is called the City Manager. The government type in the city of Ciudad Ayala is council-manager.` | `Ciudad_Ayala | populationMetro | 1777539 ; Ciudad_Ayala | leaderTitle | "City Manager" ; Ciudad_Ayala | type | City ; Ciudad_Ayala | populationDensity | 1604.0 ; Ciudad_Ayala | governmentType | Council-manager_government` | `Ciudad_Ayala | populationDensity | 1604.0 (inhabitants per square kilometre) ; Ciudad_Ayala | leaderTitle | "City Manager" ; Ciudad_Ayala | populationTotal | 1777539 ; Ciudad_Ayala | governmentType | "Council–manager"` | Bỏ triple `type`, nhầm relation population và thêm diễn giải vào object. |

### 5.5. Cách tính chỉ số

Mỗi đầu ra được parse thành tập triple; một triple đúng khi cả ba trường subject, relation và object khớp. `micro_precision = TP / số triple dự đoán`, `micro_recall = TP / số triple tham chiếu`, và `micro_f1` là trung bình điều hòa của precision và recall. Strict score phân biệt hoa thường và giữ nguyên underscore. Normalized score chuẩn hóa Unicode, chữ hoa/thường, underscore, khoảng trắng và dấu nháy ở hai đầu trường; đây là chỉ số phụ, không thay cho strict F1. Parser và evaluator nằm trong [evaluate.py](evaluate.py).

## VI. Discussion & Error Analysis

### 6.1. Mức độ phức tạp theo số triple

Phân tích 1.779 mẫu test cho thấy exact match giảm khi số triple tham chiếu tăng, dù micro F1 theo triple không giảm tương ứng:

| Số triple gold | n | Precision | Recall | F1 | Exact match | Input nhiều câu |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 369 | 0.395 | 0.444 | 0.418 | 43,9% | ~2% |
| 2–3 | 699 | 0.480 | 0.516 | 0.497 | 33,9% | ~18% |
| 4 trở lên | 711 | 0.498 | 0.523 | 0.510 | 17,7% | ~77% |

Model thường tìm được một phần quan hệ trong ví dụ phức tạp, nhưng xác suất khớp toàn bộ triple cùng lúc thấp hơn. Nhóm nhiều triple cũng chứa nhiều input nhiều câu hơn; số triple và độ phức tạp input thay đổi đồng thời nên không thể quy toàn bộ chênh lệch cho riêng một yếu tố.

### 6.2. Thiếu triple, hallucination và sai relation

Trong phân tích lỗi SFT, 1.690/5.639 triple tham chiếu (30,0%) không được ghép với triple dự đoán theo alignment đang dùng. Phân tích heuristic đánh dấu 499 triple hallucination, tương đương 8,3% số triple dự đoán, và 312/1.779 mẫu có ít nhất một trường hợp. Đây là ước lượng: so khớp thực thể theo token có thể nhầm khác biệt cách viết với thực thể bịa. Các relation thường gặp trong nhóm bị đánh dấu gồm `birthPlace`, `birthDate`, `nationality`, `deathPlace`, `deathDate` và `leader`; model đôi khi bổ sung kiến thức nền không được câu nêu.

Phân tích relation ghi nhận 517 trường hợp dùng nhầm relation gần nghĩa hoặc liên quan. Một số cặp thường gặp là `citizenship` / `nationality`, `staff` / `academicStaffSize`, `musicComposer` / `composer`, `populationMetro` / `populationTotal`, `campus` / `city`, `runtime` / `runningTime`, và `writer` / `author`. Có cặp gần đồng nghĩa trong một số ngữ cảnh, nhưng evaluator strict vẫn tính là sai nếu nhãn khác nhau.

### 6.3. Tác động và giới hạn của self-consistency

Voting loại nhiều triple không ổn định nên precision tăng mạnh; đổi lại, triple đúng nhưng ít được sampling lặp lại cũng bị loại, làm recall giảm. Kết quả `k=3` trên test chỉ là đánh giá độc lập nếu ngưỡng đã được chọn bằng validation và giữ cố định. Dùng test để thử nhiều ngưỡng rồi báo ngưỡng tốt nhất sẽ làm số test lạc quan.

Các giới hạn còn lại gồm: dữ liệu WebNLG có phân phối quan hệ và cách diễn đạt riêng; strict exact-match phạt khác biệt trình bày như tên quan hệ hoặc chuẩn hóa entity; một lần chạy chưa đủ để ước lượng độ biến động theo seed. GRPO là hướng thử nghiệm riêng, nhưng chưa có kết quả train/evaluate hoàn tất trong các số liệu được báo cáo ở đây, nên không đưa vào bảng so sánh.

## Tài liệu tham khảo

- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Qwen3.5 architecture documentation](https://huggingface.co/docs/transformers/main/model_doc/qwen3_5)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
