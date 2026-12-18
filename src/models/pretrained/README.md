# Text2KG với mô hình pretrained Qwen3.5-2B

Tài liệu này mô tả nhánh **pretrained model**: SFT Qwen3.5-2B bằng LoRA, self-consistency ở bước suy luận và thử nghiệm cải tiến bằng GRPO. Kiến trúc Transformer tự cài đặt từ đầu được trình bày riêng trong [README Transformer](../transformer/README.md).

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

## III. Related Work

### Trích xuất quan hệ theo hướng sinh văn bản

Các phương pháp trích xuất quan hệ truyền thống thường nhận diện thực thể rồi phân loại quan hệ giữa các cặp thực thể. Hướng **generative information extraction** biểu diễn triple thành chuỗi và dùng một mô hình sinh để dự đoán trực tiếp các bộ ba từ văn bản. GenIE và REBEL là những ví dụ về cách đặt bài toán trích xuất bộ ba theo hướng sinh tuần tự [GenIE](https://aclanthology.org/2022.naacl-main.342/), [REBEL](https://aclanthology.org/2021.findings-emnlp.204/). Pipeline pretrained ở đây cũng sinh chuỗi `subject | relation | object`, nhưng dùng một LLM instruction-tuned và fine-tune trên dữ liệu của dự án.

WebNLG được xây dựng chủ yếu cho chiều **RDF-to-text**: chuyển tập triple thành câu tự nhiên [WebNLG Challenge 2020](https://synalp.gitlabpages.inria.fr/webnlg-challenge/challenge_2020/). Dự án tận dụng các cặp dữ liệu này theo chiều ngược lại — câu làm input, triple làm target — để khảo sát bài toán text-to-triples. Vì vậy, kết quả ở đây nên được hiểu là đánh giá trên cách chuyển đổi dữ liệu WebNLG của dự án, không phải kết quả trực tiếp của tác vụ WebNLG nguyên bản.

### Mô hình pretrained và tinh chỉnh tiết kiệm tham số

Pretrained language models có thể được thích nghi cho tác vụ mới bằng supervised fine-tuning. LoRA giữ cố định trọng số nền và học các cập nhật hạng thấp, giảm số tham số phải huấn luyện so với full fine-tuning [LoRA](https://arxiv.org/abs/2106.09685). Dự án áp dụng cách này cho Qwen3.5-2B để fine-tune tác vụ trích xuất bộ ba trong giới hạn tài nguyên GPU; lựa chọn LoRA ở đây là quyết định về chi phí huấn luyện, không phải khẳng định nó luôn đạt chất lượng cao hơn full fine-tuning.

### Self-consistency và tối ưu policy

Self-consistency ban đầu lấy nhiều mẫu đầu ra thay cho greedy decoding rồi tổng hợp các câu trả lời nhất quán [Wang et al., 2023](https://arxiv.org/abs/2203.11171). Trong pipeline này, phương pháp được điều chỉnh bằng cách vote trên từng triple giữa các completion. Đây là bước hậu xử lý khi suy luận, không cập nhật trọng số mô hình.

GRPO được giới thiệu trong DeepSeekMath như một biến thể của PPO, dùng nhóm đầu ra và phần thưởng tương đối để cập nhật policy [DeepSeekMath](https://arxiv.org/abs/2402.03300). Dự án thử áp dụng ý tưởng đó sau SFT: sinh nhiều completion cho một input và dùng triple F1 làm reward. Bài báo gốc nghiên cứu suy luận toán học; việc dùng GRPO cho trích xuất Text-to-Triples là hướng thử nghiệm của dự án, và hiệu quả cần được xem qua kết quả thực nghiệm ở các mục sau.

## IV. Methodology

### 4.1. Mô hình pretrained được chọn

Thí nghiệm dùng `Qwen/Qwen3.5-2B`, một mô hình instruction-tuned sinh văn bản theo điều kiện. Đây là mô hình đa phương thức gồm language model tự hồi quy kiểu decoder-only và vision encoder. Tổng quan dưới đây tập trung vào cấu hình của nhánh ngôn ngữ dùng trong Text2KG.

Language model có khoảng 2 tỷ tham số, 24 lớp, hidden dimension 2.048 và FFN intermediate dimension 6.144. Các lớp được xếp thành sáu chu kỳ, mỗi chu kỳ gồm ba lớp Gated DeltaNet (linear attention) và một lớp Gated Attention (full attention). Mỗi lớp Gated DeltaNet có 16 head cho QK và 16 head cho V, với head dimension 128 và convolution kernel 4. Mỗi lớp Gated Attention dùng Grouped-Query Attention với 8 query head và 2 key/value head; head dimension là 256, trong đó RoPE áp dụng trên 64 chiều. Vocabulary có 248.320 token và embedding đầu vào được chia sẻ với LM output. Model card công bố context length tối đa là 262.144 token.

Model cũng có vision encoder 24 block với patch size 16 và spatial merge 2×2. Dữ liệu WebNLG trong thí nghiệm chỉ có văn bản, vì vậy pipeline không đưa ảnh hoặc video qua vision encoder. Cấu hình có một lớp Multi-Token Prediction (MTP), nhưng lần chạy được báo cáo không dùng MTP làm speculative drafter.

Qwen3.5-2B được chọn để khảo sát chất lượng Text-to-Triples trong giới hạn GPU của Kaggle: quy mô 2 tỷ tham số là mức có thể fine-tune bằng LoRA trên môi trường này, còn instruction tuning phù hợp với cách định dạng yêu cầu bằng system prompt. Đây là lựa chọn theo tài nguyên và mục tiêu so sánh với Transformer huấn luyện từ đầu, không hàm ý model chắc chắn tốt hơn mọi baseline. Thông tin kiến trúc lấy từ [model card Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) và [config chính thức](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json); cách tích hợp vào Transformers xem tại [tài liệu Qwen3.5](https://huggingface.co/docs/transformers/main/model_doc/qwen3_5).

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

Fine-tuning toàn bộ mô hình sẽ cập nhật các trọng số pretrained. LoRA (Low-Rank Adaptation) giữ cố định trọng số nền và thêm các ma trận nhỏ có thể huấn luyện vào một số lớp tuyến tính. Nhờ chỉ cập nhật adapter, số tham số cần gradient và optimizer state giảm, thuận tiện hơn khi fine-tune trong giới hạn VRAM. LoRA giảm chi phí cập nhật, nhưng tự nó không bảo đảm chất lượng tốt hơn full fine-tuning.

Với trọng số gốc $W_0$, LoRA biểu diễn phần cập nhật dưới dạng hạng thấp:

$$
W=W_0+\frac{\alpha}{r}BA,
$$

trong đó $r$ là rank và $\alpha$ là hệ số scale. Cấu hình dùng `r=8`, `alpha=16`, dropout `0.1`, không train bias. Adapter chỉ gắn vào các projection trong language model: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`; vision tower không được fine-tune.

### 4.3. Cải tiến suy luận: self-consistency

Self-consistency không thay đổi trọng số model. Với mỗi input, sampling sinh nhiều candidate độc lập; parser chuyển từng candidate thành tập triple, rồi voting giữ triple xuất hiện ít nhất $k$ lần:

$$
\hat{T}(x)=\{t:\operatorname{count}(t,C_1,\ldots,C_n)\geq k\}.
$$

Lần chạy được báo cáo dùng $n=4$, temperature `0.7`, top-p `0.9`, seed `42`; validation chọn `k=3`. Ngưỡng này được giữ nguyên khi chạy test. Triple bịa hoặc không ổn định thường ít được lặp lại, nên voting có thể tăng precision. Đổi lại, triple đúng nhưng không được sampling lặp đủ số lần cũng bị loại, làm giảm recall. Chi phí sinh xấp xỉ bốn lần greedy.

### 4.4. Cải tiến bằng reinforcement learning: GRPO

GRPO bắt đầu từ SFT LoRA adapter, sinh các completion cho cùng prompt, chấm mỗi completion bằng strict triple F1, rồi cập nhật policy để tăng xác suất các completion có reward cao. Với tập triple dự đoán $P$ và tham chiếu $G$:

$$
R(P,G)=F_1(P,G)=\frac{2|P\cap G|}{|P|+|G|},
$$

với reward bằng 0 khi mẫu số bằng 0. Các completion của một prompt được so sánh tương đối trong nhóm. Khi reward trong nhóm giống nhau, lợi thế tương đối gần 0 và nhóm đó cung cấp ít tín hiệu cập nhật. Cấu hình đã lưu dùng `num_generations=5`, loss `dapo`, `beta=0` (không thêm KL penalty với reference model), learning rate `5e-6`, một epoch, batch mỗi thiết bị `1` và gradient accumulation `4`.

GRPO tiếp tục cập nhật LoRA của SFT; nó không train lại base Qwen3.5. Pilot dùng 1.500 prompt lấy từ validation gốc để train và giữ 167 mẫu validation còn lại làm held-out. Test 1.779 mẫu chỉ dùng cho báo cáo cuối. Vì phần lớn validation được dùng cho GRPO, held-out chỉ còn 167 mẫu; kết quả test là số đo cuối, không dùng để chọn cấu hình.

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
| Self-consistency | 4 candidate, temperature 0.7, top-p 0.9, seed 42, vote threshold `k=3` (chọn trên validation) |
| GRPO | Khởi tạo từ SFT LoRA; 1.500 prompt train, 167 held-out; 1 epoch; learning rate `5e-6`; 5 generations/prompt; DAPO loss; `beta=0` |

Cấu hình SFT nằm trong [fine_tuning.yaml](../../../configs/fine_tuning.yaml). Qwen3.5 cần phiên bản Transformers mới; sinh dự đoán dùng vLLM. Quy trình SFT nằm trong `scripts/prepare_data_sft.py`, `scripts/run_train_sft.py`, `scripts/run_predict.py` và `scripts/run_evaluate.py`. Self-consistency chạy bằng [self_consistency_validation.py](../../../self_consistency_validation.py) hoặc [notebook Kaggle](../../../notebooks/self_consistency_qwen35_kaggle.ipynb). GRPO train và đánh giá trong [notebook Kaggle độc lập](../../../notebooks/grpo_qwen35_train_eval_kaggle.ipynb). Log và prediction được lưu dưới `outputs/`.

### 5.2. Loss trong quá trình SFT

Training log ghi train loss mỗi 10 bước và validation loss sau mỗi epoch. Validation loss giảm từ `0.06275` ở epoch 1 xuống `0.04740` ở epoch 2. Train loss tổng hợp của Trainer là `0.07653`; thời gian train ghi trong log là khoảng 10.539 giây. Đường train dao động theo từng log batch, vì vậy nên đọc xu hướng tổng thể cùng validation loss.

![Train loss và validation loss của Qwen3.5-2B LoRA SFT](figures/sft_loss_curve.svg)

Nguồn hình: [training_log.jsonl](../../../outputs/Qwen3.5-2B-text2kg-lora/logs_sft/training_log.jsonl). Hình được dựng từ log của lần train có 4.430 bước.

### 5.3. Reward và loss trong quá trình GRPO

Log của run GRPO ghi reward triple-F1 trung bình khoảng `0.861` qua 1.875 optimizer steps; trung bình 10% log đầu là `0.818`, 10% cuối là `0.865`. Đường reward tăng nhẹ nhưng dao động theo batch. Loss là objective GRPO/DAPO, không phải cross-entropy SFT; giá trị có thể âm và không nên so trực tiếp với SFT loss. Log này không chứa validation reward theo checkpoint.

![Reward và loss của Qwen3.5-2B GRPO](figures/grpo_training_curves.svg)

Nguồn: [trainer_state.json](../../../outputs/Qwen3.5-2B-text2kg-lora/checkpoints_grpo/checkpoint-1875/trainer_state.json). Mỗi điểm là một log cách 5 optimizer steps; đường đậm là trung bình trượt 25 điểm.

### 5.4. Kết quả định lượng trên test

Bảng dùng 1.779 mẫu test. Strict yêu cầu khớp cả subject, relation và object; normalized là chỉ số phụ để đo ảnh hưởng của khác biệt trình bày. SFT greedy và GRPO greedy được đánh giá bằng cùng evaluator; self-consistency dùng bốn candidate và `k=3` đã chọn từ validation.

| Phương pháp | TP / triple dự đoán | Strict P | Strict R | Strict F1 | Normalized P | Normalized R | Normalized F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B SFT + greedy | 2.788 / 5.995 | 0.4651 | 0.4944 | 0.4793 | 0.4857 | 0.5162 | 0.5005 |
| Qwen3.5-2B SFT + self-consistency (`k=3`) | 2.598 / 3.997 | **0.6500** | 0.4607 | **0.5392** | **0.6710** | 0.4756 | **0.5567** |
| Qwen3.5-2B GRPO + greedy | 2.806 / 5.797 | 0.4840 | **0.4976** | 0.4907 | 0.5076 | **0.5217** | 0.5146 |

So với SFT greedy được đánh giá cùng pipeline, GRPO tăng strict precision `1.90` điểm phần trăm, recall `0.32` điểm và F1 `1.14` điểm. GRPO dự đoán ít hơn 198 triple nhưng có thêm 18 true positive. Self-consistency có F1 cao hơn nhờ precision tăng mạnh, song recall thấp hơn; phương pháp này cần sampling nhiều lần nên tốn inference hơn.

| Chỉ số phụ | SFT greedy | SFT self-consistency `k=3` | GRPO greedy |
|---|---:|---:|---:|
| Segment lỗi theo literal semicolon split | 14 | 0 | 9 |
| Normalized F1 | 0.5005 | 0.5567 | 0.5146 |

Kết quả self-consistency validation: greedy strict F1 `0.9099`; vote `k=2` đạt `0.9107`, `k=3` đạt `0.9135`, `k=4` đạt `0.8951`. Vì `k=3` được chọn trên validation, test chỉ áp dụng ngưỡng đó, không quét lại các ngưỡng.

Nguồn số liệu: [metrics SFT](../../../outputs/prediction_qwen35_sft/metrics_sft.json), [metrics GRPO](../../../outputs/prediction_qwen35_sft/metrics_grpo_test.json), [summary self-consistency test](../../../outputs/self_consistency_qwen35/test/summary.json) và [summary self-consistency validation](../../../outputs/self_consistency_qwen35/validation/summary.json). Validation self-consistency đạt F1 `0.9135`, trong khi test đạt `0.5392` (chênh `37.43` điểm phần trăm). Khoảng cách lớn này cần được xem là cảnh báo về độ khác biệt giữa hai split hoặc lần chạy; ngưỡng được chọn trên validation không đảm bảo chuyển tốt sang test.

### 5.5. Đánh giá định tính

Các ví dụ dưới đây lấy từ prediction thực tế của SFT trên test. Chúng cho thấy cả trường hợp chính xác, sai relation và khó khăn khi cần nhiều triple.

| Input | Gold | SFT prediction | Nhận xét |
|---|---|---|---|
| `Nie Haisheng, born on October 13, 1964, worked as a fighter pilot.` | `Nie_Haisheng \| birthDate \| 1964-10-13 ; Nie_Haisheng \| occupation \| Fighter_pilot` | `Nie_Haisheng \| birthDate \| 1964-10-13 ; Nie_Haisheng \| occupation \| Fighter_pilot` | Trích xuất chính xác cả hai triple. |
| `MotorSport Vision is located in the city of Fawkham.` | `MotorSport_Vision \| city \| Fawkham` | `MotorSport_Vision \| location \| Fawkham` | Subject và object đúng nhưng relation sai; strict evaluator tính là mismatch. |
| `Ciudad Ayala is a city with population density and population of 1604 and 1777539 respectively, where the leader is called the City Manager. The government type in the city of Ciudad Ayala is council-manager.` | `Ciudad_Ayala \| populationMetro \| 1777539 ; Ciudad_Ayala \| leaderTitle \| "City Manager" ; Ciudad_Ayala \| type \| City ; Ciudad_Ayala \| populationDensity \| 1604.0 ; Ciudad_Ayala \| governmentType \| Council-manager_government` | `Ciudad_Ayala \| populationDensity \| 1604.0 (inhabitants per square kilometre) ; Ciudad_Ayala \| leaderTitle \| "City Manager" ; Ciudad_Ayala \| populationTotal \| 1777539 ; Ciudad_Ayala \| governmentType \| "Council–manager"` | Bỏ triple `type`, nhầm relation population và thêm diễn giải vào object. |

### 5.6. Ví dụ định tính GRPO

Ví dụ GRPO được đối chiếu với SFT trên cùng input và target test:

| Input | Gold | SFT | GRPO | Nhận xét |
|---|---|---|---|---|
| `Super Capers was distributed by the public company Lionsgate. It was also distributed by Roadside Attractions.` | `Super_Capers \| distributor \| Roadside_Attractions ; Lionsgate \| type \| Public_company ; Super_Capers \| distributor \| Lionsgate` | Bỏ triple `Lionsgate \| type \| Public_company`, thêm `parentCompany` và dùng object `Lionsgate_(company)`. | Sinh đúng ba triple gold. | GRPO sửa được hai triple sai và khôi phục triple bị thiếu. |
| `Ciudad Ayala is a city.` | `Ciudad_Ayala \| type \| City` | `Ciudad_Ayala \| type \| Cities` | `Ciudad_Ayala \| type \| City` | Sửa được khác biệt số ít/số nhiều. |
| `McVeagh of the South Seas was distributed by Alliance Films Corporation.` | `McVeagh_of_the_South_Seas \| distributor \| Alliance_Films_Corporation` | Đúng relation `distributor`. | Dùng `distributedBy`. | GRPO vẫn có thể đổi sang relation không khớp schema. |

### 5.7. Cách tính chỉ số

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

### 6.4. Tác động và giới hạn của GRPO

Phân loại theo tập triple strict cho thấy số mẫu exact tăng từ `495/1.779` với SFT lên `509/1.779` với GRPO. Nhóm mixed vẫn chiếm khoảng 69% (SFT 1.229 mẫu, GRPO 1.225); extra-only giảm từ 25 xuống 10, còn missing-only tăng từ 30 lên 35. Heuristic ghép triple thiếu/thừa theo cùng subject và object nhưng khác relation đếm 421 trường hợp ở SFT và 445 ở GRPO. Đây là phép dò đơn giản, không phải metric chính thức, nhưng gợi ý GRPO chưa giải quyết nhầm relation.

Pilot chỉ dùng 1.500 prompt GRPO; nhiều candidate cho mỗi prompt làm tăng số completion được chấm nhưng không tăng số input đa dạng. Trong training log, `frac_reward_zero_std` trung bình khoảng `0.477`, cho thấy trung bình các nhóm completion trong log thường có reward đồng nhất; các nhóm này tạo ít tín hiệu cập nhật. Vì vậy cải thiện nhỏ có thể liên quan cả quy mô prompt lẫn độ phân biệt của reward. Một lần chạy và test F1 chưa đủ để kết luận tăng dữ liệu hoặc thêm epoch chắc chắn sẽ tốt hơn; cần xem held-out validation và tránh chỉnh cấu hình trên test.

Các giới hạn chung gồm: dữ liệu WebNLG có phân phối quan hệ/cách diễn đạt riêng; strict exact-match phạt khác biệt tên relation và cách chuẩn hóa entity; kết quả hiện tại chưa đo biến động theo nhiều seed.

## Tài liệu tham khảo

- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Qwen3.5 architecture documentation](https://huggingface.co/docs/transformers/main/model_doc/qwen3_5)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
