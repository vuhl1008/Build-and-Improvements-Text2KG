# Tổng hợp Cải tiến Text2KG Transformer & Speculative Decoding

Tài liệu này giải thích **dễ hiểu, trực quan và đầy đủ** toàn bộ các cải tiến đã thực hiện trên nhánh `hung-upgrade` cho bài toán **Trích xuất Đồ thị Tri thức từ Văn bản (Text-to-Triples / WebNLG+ 2020)** bằng kiến trúc **Transformer Encoder–Decoder xây dựng từ đầu**.

---

## 1. Bức tranh tổng quan: Mình đã cải tiến những gì?

Mô hình gốc (Baseline theo *"Attention Is All You Need"*, Vaswani et al. 2017) có 3 hạn chế lớn:
1. **Kiến trúc & Huấn luyện**: dùng Positional Encoding cố định (Sinusoidal), Post-LN dễ bất ổn gradient khi lên 6 tầng, chưa có Warmup/Label Smoothing/Gradient Clipping.
2. **Tốc độ sinh chuỗi (Inference) rất chậm**: ở mỗi bước sinh token, `greedy_decode` cũ phải chạy lại Decoder từ token đầu tiên (không có KV-Cache), và chỉ sinh được từng token một (`1 token / 1 forward pass`).
3. **Thiếu hệ thống đánh giá & phân tích lỗi**: chưa có bộ tính metric WebNLG (Micro/Macro F1, Exact-set, Parse Error, chia nhóm `1 / 2 / ≥3` bộ ba) và chưa phân tách lỗi Seen vs. Unseen.

Toàn bộ cải tiến được tổ chức thành **4 trụ cột**:

```mermaid
flowchart LR
    A["1. Kiến trúc<br/>RoPE + Pre-Norm + Weight Tying"] --> B["2. Huấn luyện<br/>Warmup + Cosine LR + Label Smoothing + Shared Tokenizer"]
    B --> C["3. Tăng tốc Inference (Lossless)<br/>KV-Cache + PLD + PLD-v2 + Small Draft Model"]
    C --> D["4. Đánh giá & Phân tích lỗi<br/>evaluate.py + error_analysis.py + Kaggle Runner"]
```

---

## 2. Trụ cột 1: Cải tiến Kiến trúc Transformer

### 2.1. Rotary Position Embedding — RoPE (`--use-rope`)
- **File**: `src/models/transformer/modules/embeddings.py` (`RotaryEmbedding`), `src/models/transformer/modules/attention.py`
- **Vấn đề của Sinusoidal gốc**: Cộng trực tiếp vector vị trí cố định vào đầu vào Embedding; khả năng tổng quát hóa theo độ dài chuỗi kém hơn khi số bộ ba thay đổi (`1`, `2`, `≥3` bộ ba).
- **Cách cải tiến**:
  - Xoay trực tiếp cặp vector `Query (Q)` và `Key (K)` theo góc phụ thuộc `position_ids`, giúp tích vô hướng $Q_i \cdot K_j$ tự động mã hóa **khoảng cách tương đối $(i - j)$**.
  - **Quy tắc quan trọng cho Encoder–Decoder**: **CHỈ áp dụng RoPE cho Self-Attention** (`context is None` ở Encoder và Decoder), **KHÔNG áp dụng cho Cross-Attention** (`context is not None`), vì chỉ số vị trí trong câu tiếng Anh nguồn và vị trí trong chuỗi bộ ba đích không nằm cùng hệ tọa độ.
  - Khi bật `--use-rope`, bỏ cộng `PositionalEmbedding` ở đầu vào (chỉ dùng `TokenEmbedding`).
  - Rất thân thiện với **KV-Cache & Speculative Decoding**: `K` được xoay theo `position_ids` trước khi lưu vào cache, nên khi rollback cache không bao giờ phải tính lại vị trí.

### 2.2. Pre-LayerNorm (`--pre-norm`) & Weight Tying (`--tie-weights`)
- **File**: `src/models/transformer/config.py`, `src/models/transformer/model.py`, `src/models/transformer/modules/layers.py`
- **Pre-Norm**: Chuẩn hóa `LayerNorm(x)` *trước* khi đưa vào Attention/FFN thay vì sau phép cộng residual (Post-Norm). Giúp gradient chảy thẳng qua nhánh residual, **khắc phục lỗi nổ gradient** khi train mô hình 6 tầng (`d_model=512`) từ đầu.
- **Weight Tying**: Chia sẻ chung ma trận trọng số giữa `TokenEmbedding` (đầu vào) và `ProjectionLayer` (đầu ra), giúp giảm tham số thừa và hạn chế overfitting.

---

## 3. Trụ cột 2: Cải tiến Quy trình Huấn luyện (`train.py`)

- **File**: `src/models/transformer/train.py`, `src/models/transformer/config.py`
- **Linear Warmup + Cosine Decay (`--warmup-ratio 0.1`)**: Tăng dần learning rate trong 10% bước đầu rồi giảm mượt theo hàm cosine xuống 5% LR gốc, giúp Transformer 6 tầng hội tụ ổn định.
- **Label Smoothing (`--label-smoothing 0.1`)**: Làm mềm nhãn target khi tính Cross-Entropy lúc train để mô hình không quá tự tin (overconfident) vào tập train. *(Lúc tính `validation_loss` vẫn dùng Cross-Entropy chuẩn không smoothing).*
- **Gradient Clipping (`--grad-clip 1.0`) & AdamW (`betas=(0.9, 0.98)`, `weight_decay=0.01`)**: Ngăn gradient bùng nổ đột ngột.
- **Shared Tokenizer (`--tokenizer-path`)**: Cho phép nạp trực tiếp bộ tokenizer từ file `tokenizer.json` hoặc từ checkpoint `.pt` của Target Model (ví dụ `best_improved.pt`). Đây là **điều kiện bắt buộc** để train **Small Draft Model** dùng chung 100% bảng từ vựng với Target Model.
- **Lưu lịch sử huấn luyện (`history.json`)**: Tự động ghi `epoch`, `train_loss`, `validation_loss`, `lr` sau mỗi epoch để vẽ biểu đồ Loss trong báo cáo.

> **Kết quả hội tụ trên Target 6L (`d_model=512`, RoPE + Pre-Norm + Weight Tying)**: `validation_loss` giảm mượt từ **`0.9973`** (epoch 1) xuống **`0.1120`** (epoch 13).

---

## 4. Trụ cột 3: Tăng tốc Inference — KV-Cache & Speculative Decoding (100% Lossless)

Đây là phần cốt lõi giúp tăng tốc sinh chuỗi mà **giữ nguyên 100.0% từng token đầu ra** (không giảm bất kỳ phần trăm F1 nào).

### 4.1. KV-Cache cho cả Self-Attention & Cross-Attention
- **File**: `src/models/transformer/modules/attention.py`, `decoder_block.py`, `decoder.py`, `model.py`, `decoding.py`
- **Vấn đề của `greedy_decode` cũ**: Để sinh token thứ $t$, mô hình truyền lại toàn bộ chuỗi dài $t$ từ đầu và tính lại toàn bộ `K, V` cũ → độ phức tạp tăng nhanh theo độ dài chuỗi.
- **Cải tiến**:
  - **Self-Attention KV-Cache**: Lưu `(K, V)` của `past_len` token đã sinh; mỗi bước mới chỉ tính cho token mới (hoặc cụm $\gamma + 1$ token khi verify) rồi nối `torch.cat((past_k, new_k), dim=2)`.
  - **Cross-Attention KV-Cache**: Vì `memory` từ Encoder không đổi suốt quá trình decode, `K, V` của Cross-Attention chỉ cần tính **1 lần duy nhất** ở bước đầu rồi tái sử dụng cho mọi bước sau.
  - **Positional Offset (`offset`)**: Bổ sung `offset` vào `PositionalEmbedding` và `position_ids` vào `RotaryEmbedding` để các token mới nhận đúng chỉ số vị trí `past_len, past_len + 1, ...`.
  - **Shifted Causal Mask**: Khi verify đồng thời $q$ token mới trên $k = \text{past\_len} + q$ key, mặt nạ nhân quả chính là $q$ hàng cuối của ma trận tam giác trên:
    ```python
    causal_mask = torch.ones(q_len, k_len, dtype=torch.bool, device=x.device).triu(diagonal=past_len + 1)
    ```
  - **KV-Cache Rollback (`truncate_past_kvs`)**: Khi Speculative Decoding phát hiện draft sai ở vị trí `mismatch_idx`, cắt bỏ ngay các cột `(K, V)` sai khỏi Self-Attention cache (`[:, :, :valid_len, :]`), giữ nguyên Cross-Attention cache.

#### Ví dụ trực quan về Verify song song & KV Rollback
Giả sử đang sinh `BOS Aarhus | leader | Jacob _ Bundsgaard`:
- `past_kvs` đã lưu **5 token đầu** (`0..4`: `BOS, Aarhus, |, leader, |`) → `past_len = 5`.
- Token vừa chốt (chưa qua Decoder) là `Jacob` (vị trí `5`).
- Drafter đoán 2 token: `["_", "Smith"]` (vị trí `6, 7`).
- Ta đưa cục `chunk = [Jacob, _, Smith]` (3 token) vào Target Decoder **trong 1 lần chạy duy nhất**:

```text
Đầu vào (chunk):     [pos 5: Jacob]    [pos 6: _]          [pos 7: Smith]
                           ↓               ↓                     ↓
Target đoán ra:      "_"               "Bundsgaard"        (bỏ qua)
So với Drafter:      draft[0] = "_"    draft[1] = "Smith"
Kết quả:             KHỚP ✅            SAI ❌ (dừng & sửa!)
```

- **Kết quả**: Chấp nhận `"_"` + lấy đáp án sửa `"Bundsgaard"` của Target (**+2 token chỉ với 1 lần chạy Target**).
- **Rollback**: Cắt `past_kvs` từ độ dài `8` (`0..7`) về **`valid_len = 5 + 1 + 1 = 7`** (`0..6`), xóa sạch vị trí `7` (`Smith`). Vòng sau `"Bundsgaard"` vào đúng vị trí `7`!

---

### 4.2. Ba biến thể Speculative Decoding đã cài đặt trong `decoding.py`

Mọi biến thể đều theo đúng khung **Draft → Parallel Verify → Accept/Reject + Rollback** và được kiểm chứng **100% lossless** (khớp từng token với `greedy_decode`):

| Chế độ | Tên hàm | Loại Drafter | Cách hoạt động |
|---|---|---|---|
| `greedy` | `greedy_decode_uncached` | Không có | Baseline gốc, không KV-Cache (chậm nhất). |
| `greedy_cached` | `greedy_decode_cached` | Không có | Autoregressive có KV-Cache (Self + Cross). |
| `pld` | `speculative_decode_pld` | **Training-free** (Prompt Lookup gốc) | Tìm hậu tố khớp trong câu nguồn `src` để copy $\gamma$ token (tốn ~microsecond trên CPU). |
| `pld_v2` | `speculative_decode_pld` *(nâng cao)* | **Training-free chuyên biệt WebNLG** | Gồm 3 nâng cấp bên dưới — **nhanh nhất thực tế (`2.09×`)**! |
| `draft_model` | `speculative_decode_draft_model` | **Small Neural Draft Model** (2L, `d=128`) | Mô hình nhỏ 2 tầng đoán tuần tự $\gamma$ token, Target 6 tầng verify song song; đồng bộ 2 bộ KV-Cache (`target_kvs` & `draft_kvs`). |

#### Tại sao `pld_v2` vượt trội hẳn `pld` gốc trên WebNLG?
`pld` gốc trên WebNLG chỉ đạt `acceptance_rate α = 17.8%` vì 3 lý do đặc thù dữ liệu, và `pld_v2` giải quyết trực tiếp cả 3:
1. **Underscore-Normalized Source Pool**: Câu nguồn viết thực thể bằng dấu cách (`"Jacob Bundsgaard"`), nhưng target dùng gạch dưới (`Jacob_Bundsgaard`) → BPE ra token ID khác nhau. `pld_v2` encode thêm phiên bản `source_text.replace(" ", "_")` và ưu tiên lặp Subject từ `generated_ids[:-1]` (các triple trong cùng câu thường chung Subject).
2. **Adaptive Draft Length** *(ý tưởng SuffixDecoding)*: Khớp `1-gram` rất dễ trùng ngẫu nhiên nên chỉ đoán `1` token; khớp từ `≥2-gram` trở lên mới đoán đủ `gamma` token → giảm mạnh tỷ lệ đoán sai.
3. **Train N-gram Datastore (`build_ngram_datastore`)** *(ý tưởng REST)*: Khi không khớp trong câu hiện tại (ví dụ đang tới đoạn ` | predicate | ` hoặc ` ; `), tra cứu $O(1)$ từ bảng n-gram xây sẵn trên tập `train` targets.

> **Lưu ý đo tốc độ GPU**: Mọi hàm trong `decoding.py` đều gọi `torch.cuda.synchronize()` trước và sau `time.perf_counter()` để đo wall-clock latency trên GPU CUDA chính xác tuyệt đối.

---

## 5. Trụ cột 4: Hệ thống Đánh giá, Phân tích Lỗi & Tự động hóa Kaggle

- **`src/models/transformer/evaluate.py`**:
  - Parse chuỗi `S | P | O ; ...` thành `set` bộ ba (tự loại trùng lặp, không phụ thuộc thứ tự).
  - Tính đầy đủ metric chuẩn đề bài: **Micro Precision / Recall / F1 (FULL TRIPLE)**, **Macro F1**, **Exact-set Accuracy**, **Unparseable Rate**, và phân rã theo nhóm **`1`, `2`, `≥3` bộ ba**.
  - Thực hiện **GPU Warmup**, so sánh đồng thời nhiều chế độ trên **cùng 1 checkpoint `best.pt`**, kiểm tra **`Lossless = 100.0%`**, đo `ms/sample`, `tok/s`, `Speedup`, `Tok/Pass`, `Alpha (α)`, và xuất file JSON.
- **`src/models/transformer/error_analysis.py`**:
  - Tách riêng mẫu có **Seen predicates** vs. **Unseen predicates** (dựa trên tập quan hệ trong `train`) cho từng nhóm `1 / 2 / ≥3` bộ ba.
  - Phân loại 6 nhóm lỗi: `wrong_predicate`, `wrong_entity`, `unseen_predicate_in_ref`, `missing_triples`, `hallucinated_extra_triples`, `unparseable`, kèm in ví dụ thực tế `SRC / REF / PRED`.
- **`scripts/run_kaggle_experiments.py`**:
  - Script chạy trọn gói trên Kaggle (tải dữ liệu → train Small Draft Model 2L → benchmark 5 chế độ ở $\gamma=4$ → benchmark $\gamma=6$ → chạy Error Analysis → đánh giá Validation Seen domains) và **tự động nén toàn bộ kết quả vào `kaggle_results.zip` sau mỗi bước**.

---

## 6. Kết quả Thực nghiệm Nổi bật (`hung_result_2/`)

Toàn bộ kết quả dưới đây chạy trên **Kaggle GPU (CUDA)** với Target Model cải tiến **6 layers, `d_model=512`, 8 heads, `d_ff=2048` (RoPE + Pre-Norm + Weight Tying)** và Small Draft Model **2 layers, `d_model=128`**.

### 6.1. So sánh Tốc độ & Tính Lossless trên toàn bộ tập Test (1.779 mẫu)

Cả 8 lượt chạy đều đạt **Micro-F1 29,10%**, Macro-F1 23,89%, Exact-set 9,78% và tỷ lệ lỗi parse 6,91%. Nhanh nhất là **`pld_v2` với γ = 6**, mất khoảng **8 phút 14 giây** để sinh khoảng **87,7 nghìn token** trên 1.779 mẫu.

Hai báo cáo chỉ lưu `ms/mẫu` và `tok/s` đã làm tròn. Thời gian giải mã ước tính bằng `số mẫu × ms/mẫu ÷ 1.000` giây. Tổng token đầu ra ước tính bằng `thời gian giải mã (giây) × tok/s`. Các chế độ trong cùng một bảng sinh chuỗi token trùng nhau 100%, nên dùng chung số token ước tính trung bình của bảng. Thời gian chỉ tính phần giải mã, loại trừ khởi động GPU và chấm điểm.

#### Tại $\gamma = 4$ ([kết quả 5 chế độ](../hung_result_2/eval_all_5_modes_g4.json))

| Chế độ | Thời gian chạy (phút:giây) | Token đầu ra | ms/mẫu | tok/s | Speedup so với `greedy` | Tok/Pass | Alpha ($\alpha$) | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `greedy` (no-cache) | 17:11 | ≈ 87.700 | 579,58 | 85,0 | 1,00× | 0,98 | 0,0% | 100,0% |
| `greedy_cached` | 14:50 | ≈ 87.700 | 500,47 | 98,5 | 1,16× | 0,98 | 0,0% | 100,0% |
| `pld` (gốc) | 12:04 | ≈ 87.700 | 407,25 | 121,0 | 1,42× | 1,29 | 17,8% | 100,0% |
| **`pld_v2` (WebNLG)** | **08:39** | **≈ 87.700** | **291,98** | **168,8** | **1,98×** | **1,92** | **37,7%** | **100,0%** |
| `draft_model` (2L) | 15:52 | ≈ 87.700 | 534,98 | 92,1 | 1,08× | 2,38 | 37,7% | 100,0% |

#### Tại $\gamma = 6$ ([kết quả 3 chế độ](../hung_result_2/eval_spec_g6.json))

| Chế độ | Thời gian chạy (phút:giây) | Token đầu ra | ms/mẫu | tok/s | Speedup so với `greedy_cached` | Speedup so với `greedy` | Tok/Pass | Alpha ($\alpha$) | Lossless |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `greedy_cached` | 14:58 | ≈ 87.700 | 504,70 | 97,6 | 1,00× | 1,15× | 0,98 | 0,0% | 100,0% |
| **`pld_v2` (WebNLG)** | **08:14** | **≈ 87.700** | **277,42** | **177,6** | **1,82×** | **2,09×** | **2,04** | **31,3%** | **100,0%** |
| `draft_model` (2L) | 18:10 | ≈ 87.700 | 612,94 | 80,4 | 0,82× | 0,95× | 2,58 | 29,3% | 100,0% |

Cộng cả 8 lượt test trước khi làm tròn, thời gian giải mã khoảng **1 giờ 49 phút 59 giây** cho **701,3 nghìn token**. Mỗi lượt đều chạy lại cùng tập test. Cột so với `greedy` ở γ = 6 dùng mốc 579,58 ms/mẫu từ bảng γ = 4.

> **Phát hiện quan trọng (khớp lý thuyết $\text{Speedup} = \frac{E[\text{tokens}]}{\gamma c + 1}$)**:
> - Dù `draft_model` (2L) đạt số token chấp nhận mỗi pass cao hơn (`2.38` và `2.58` so với `1.92` và `2.04` của `pld_v2`), **wall-clock latency của `draft_model` lại chậm hơn rõ rệt** (`1.08×` ở $\gamma=4$, thậm chí giảm còn `0.82×` ở $\gamma=6$).
> - Nguyên nhân: Target Model 6L tương đối nhỏ nên chi phí chạy tuần tự $\gamma$ bước của neural draft 2L tạo ra tỷ lệ chi phí $c$ lớn. Ngược lại, **`pld_v2` tra cứu trên CPU trong microsecond ($c \approx 0$)** nên tăng $\alpha$ hơn gấp đôi so với `pld` gốc (`17.8% → 37.7%`) và đạt tốc độ nhanh nhất **`2.09×`** (`177.6 tok/s`)!

---

### 6.2. Phân tích Chất lượng: Validation (Seen Domains) vs. Test (Seen + Unseen)

Trên [tập validation](../hung_result_2/eval_validation_seen.json), `greedy_cached` giải mã 1.667 mẫu trong khoảng **11 phút 22 giây**, tương đương **66,9 nghìn token** ở 98,1 token/giây (408,98 ms/mẫu).

| Tập dữ liệu | Số mẫu | Micro-F1 | Macro-F1 | Exact-set | Parse Err | Nhóm 1 triple (F1 / Exact) | Nhóm 2 triples (F1 / Exact) | Nhóm ≥3 triples (F1 / Exact) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation (Seen)** | 1,667 | **89.84%** | **88.59%** | **68.33%** | **0.06%** | **82.93% / 82.38%** | **89.31% / 76.68%** | **90.68% / 59.62%** |
| **Test (Seen+Unseen)** | 1,779 | 29.10% | 23.89% | 9.78% | 6.91% | 4.30% / 4.34% | 24.48% / 18.05% | 32.09% / 8.95% |

**Kết luận từ Error Analysis (`hung_result_2/error_analysis_test.json`)**:
1. **Trên các domain đã học (Validation)**, kiến trúc cải tiến học cực tốt: **Micro-F1 gần 90%**, tỷ lệ lỗi cú pháp gần như bằng 0 (**`0.06%`** — chỉ 1/1.667 mẫu).
2. **Trên tập Test**, có tới **528/1.779 mẫu (`29.68%`) chứa Unseen Predicates** (quan hệ chưa từng xuất hiện trong train) → **Exact-set trên nhóm Unseen = `0.00%`** ở mọi bucket!
3. **Giới hạn cố hữu của Transformer học từ đầu (OOV Entity Distortion & Hallucination)**: Ngay cả khi predicate đã từng thấy (vd nhóm 1-triple), khi gặp thực thể hoàn toàn mới không có trong tập train, mô hình học từ đầu không có tri thức nền như Pretrained LLM nên dễ làm méo tên thực thể hoặc bịa sang thực thể tương tự đã học:
   - `SRC`: *"MotorSport Vision is located in the city of Fawkham."*
   - `REF`: `MotorSport_Vision | city | Fawkham`
   - `PRED`: `Motor_Friedkham | city | Visayor,_F.C.`

---

### 6.3. Lượt đánh giá riêng trong `result_hung`

[Báo cáo này](../result_hung/eval_improved.json) lưu trực tiếp `total_time_s` và `total_tokens` cho 1.779 mẫu. Cả ba chế độ đạt Micro-F1 29,39%. Các số liệu này được tổng hợp riêng vì kết quả khác lượt test ở mục 6.1.

| Chế độ | Thời gian giải mã (giây) | Token đầu ra | Token/giây |
|---|---:|---:|---:|
| `greedy` | 1.017,11 | 87.958 | 86,48 |
| `greedy_cached` | 915,44 | 87.958 | 96,08 |
| `pld` | 765,66 | 87.958 | 114,88 |
| **Cả ba lượt** | **2.698,21** | **263.874** | **97,80** |

---

## 7. Bản đồ File & Câu lệnh Tái lập

### Các file chính đã thêm / nâng cấp
- `src/models/transformer/modules/embeddings.py`: thêm `offset`, `position_ids`, và lớp `RotaryEmbedding` (RoPE).
- `src/models/transformer/modules/attention.py`: thêm `RoPE` (chỉ Self-Attention) và **KV-Cache** cho cả Self-Attention & Cross-Attention.
- `src/models/transformer/modules/encoder_block.py`, `decoder_block.py`, `encoder.py`, `decoder.py`, `model.py`: nối dây `use_rope`, `pre_norm`, `tie_weights`, `past_kvs`, `use_cache`, và Shifted Causal Mask.
- `src/models/transformer/config.py`, `train.py`: thêm Warmup + Cosine LR, Label Smoothing, Gradient Clipping, `--tokenizer-path`, và lưu `history.json`.
- `src/models/transformer/decoding.py`: `greedy_decode_uncached`, `greedy_decode_cached`, `speculative_decode_pld` (`pld` & `pld_v2`), `build_ngram_datastore`, `speculative_decode_draft_model`, `truncate_past_kvs`, và `torch.cuda.synchronize()`.
- `src/models/transformer/evaluate.py`: chấm trọn bộ metric WebNLG + benchmark đa chế độ.
- `src/models/transformer/error_analysis.py`: phân tích Seen/Unseen predicates & 6 nhóm lỗi.
- `scripts/run_kaggle_experiments.py`: chạy trọn gói tự động trên Kaggle và nén `kaggle_results.zip`.
- `hung_result_2/`: lưu 5 file JSON kết quả đầy đủ từ Kaggle.

### Các lệnh kiểm tra & chạy nhanh
```bash
# 1. Chạy unit test kiểm chứng 100% Exact Match cả 5 chế độ (Sinusoidal & RoPE)
python -m src.models.transformer.decoding

# 2. Kiểm tra bộ tính metric & phân tích lỗi
python -m src.models.transformer.evaluate --self-test
python -m src.models.transformer.error_analysis --self-test

# 3. Train Target Model cải tiến (6L, d=512)
python -m src.models.transformer.train \
    --num-layers 6 --d-model 512 --num-heads 8 --d-ff 2048 \
    --epochs 15 --batch-size 64 --use-rope --pre-norm --tie-weights

# 4. Chạy trọn gói Draft Model 2L + Benchmark 5 chế độ + Error Analysis + Validation
python scripts/run_kaggle_experiments.py \
    --target-checkpoint result_hung/best_improved.pt \
    --out-dir /kaggle/working/kaggle_results
```
