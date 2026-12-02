# Text2KG Transformer — các layer, tensor và dữ liệu WebNLG

Mô hình nhận một câu văn và sinh chuỗi biểu diễn các bộ ba `chủ thể | quan hệ | đối tượng`. Encoder đọc câu nguồn một lần để tạo `memory`. Ở mỗi vị trí đích, decoder kết hợp các token đích đã thấy với `memory` để dự đoán token tiếp theo.

## Quy ước shape

Các tensor đưa vào mô hình có chiều batch đứng đầu. `S` và `T` được xác định riêng cho từng batch sau khi thêm padding.

| Ký hiệu | Ý nghĩa | Giá trị trong cấu hình mặc định |
|---|---|---|
| `B` | Số mẫu trong batch | Tối đa 32 khi train |
| `S`, `T` | Độ dài chuỗi nguồn và độ dài đầu vào decoder | Mỗi chiều tối đa 512 token, kể cả token đặc biệt tương ứng |
| `L` | Độ dài chuỗi đang đi qua layer | `S` ở encoder, `T` ở decoder |
| `D`, `F` | Chiều vector mô hình (`d_model`) và chiều ẩn của feed-forward (`d_ff`) | 128 và 512 |
| `H`, `Dh` | Số attention head và chiều mỗi head | 4 và `D / H = 32` |
| `V` | Số token thực tế do `tokenizer.get_vocab_size()` trả về | 4.096 khi huấn luyện tokenizer mặc định trên tập train hiện có |

## Chức năng và shape của từng layer

| Layer | Đầu vào | Đầu ra | Phép tính |
|---|---|---|---|
| `TokenEmbedding` | Token ID `(B, L)` | `(B, L, D)` | Tra vector học được cho từng ID, rồi nhân với `√D`. |
| `PositionalEmbedding` | Token ID `(B, L)` | `(B, L, D)` | Lấy vector sin/cos cố định theo vị trí. Các mẫu dùng chung vector cho cùng vị trí. |
| `TransformerEmbedding` | Token ID `(B, L)` | `(B, L, D)` | Cộng token embedding và positional embedding. Nguồn và đích dùng chung instance này. |
| `MultiHeadAttention` | Query từ `x (B, Q, D)`. Key/value từ `context (B, K, D)` nếu có, mặc định lấy từ `x`. Mask tùy chọn ở bảng dưới. | `(B, Q, D)` | Chiếu thành query, key, value, chia theo head, tính attention có mask, rồi ghép các head và chiếu về `D`. |
| `FeedForward` | `(B, L, D)` | `(B, L, D)` | Với từng token, linear thứ nhất tạo `(B, L, F)`, GELU và dropout giữ shape này, linear thứ hai chiếu về `D`. |
| `LayerNorm` | `(B, L, D)` | `(B, L, D)` | Chuẩn hóa trên `D` đặc trưng tại từng vị trí. |
| `ResidualConnection` | `x` và đầu ra sublayer, cùng `(B, L, D)` | `(B, L, D)` | Tính `LayerNorm(x + sublayer_output)`. Hai vector được cộng tại cùng vị trí token. |
| `ProjectionLayer` | Hidden state `(B, T, D)` | Logits `(B, T, V)` | Chiếu sang từ vựng. Khi sinh token, chỉ chiếu vị trí cuối, nên `(B, D) → (B, V)`. |

Mã nguồn của các layer nằm trong [embeddings.py](modules/embeddings.py), [attention.py](modules/attention.py) và [layers.py](modules/layers.py).

### Ba lần sử dụng attention

`Q` và `K` lần lượt là số vị trí query và key. Mỗi head so sánh toàn bộ query với các key, nên tensor điểm attention có shape `(B, H, Q, K)`. Sau khi tổng hợp value, mỗi query nhận một vector đầu ra.

| Vị trí | Query | Key và value | Shape điểm attention | Mask được áp dụng |
|---|---|---|---|---|
| Self-attention ở encoder | Nguồn | Nguồn | `(B, H, S, S)` | `src_padding_mask (B, S)` |
| Self-attention ở decoder | Đích | Đích | `(B, H, T, T)` | `tgt_padding_mask (B, T)` và `causal_mask (T, T)` |
| Cross-attention ở decoder | Đích | `memory` của encoder | `(B, H, T, S)` | `src_padding_mask (B, S)` |

Các mask có kiểu `torch.bool`. Giá trị `True` chặn attention tới key tương ứng. Padding mask chọn key cần che theo từng mẫu. Causal mask chặn các cặp `(i, j)` khi `j > i`, để vị trí đích `i` chỉ thấy các token đến hết vị trí đó. Khi có cả hai mask, layer kết hợp chúng bằng phép OR.

## Các block và mô hình hoàn chỉnh

| Thành phần | Đầu vào | Đầu ra | Luồng xử lý |
|---|---|---|---|
| `EncoderBlock` | `x (B, S, D)`, padding mask nguồn `(B, S)` | `(B, S, D)` | Self-attention → residual → feed-forward → residual. |
| `Encoder` | Embedding nguồn `(B, S, D)`, padding mask nguồn `(B, S)` | `memory (B, S, D)` | Chạy lần lượt các encoder block, mặc định 2 block. |
| `DecoderBlock` | `x (B, T, D)`, `memory (B, S, D)`, ba mask ở bảng attention | `(B, T, D)` | Causal self-attention → residual → cross-attention → residual → feed-forward → residual. |
| `Decoder` | Embedding đích `(B, T, D)`, `memory (B, S, D)`, ba mask | Hidden state `(B, T, D)` | Chạy lần lượt các decoder block, mặc định 2 block. Tất cả cùng đọc `memory` do encoder tạo. |
| `Text2KGTransformer.forward` | ID nguồn `(B, S)`, ID đích `(B, T)`, ba mask | Logits `(B, T, V)` | `encode(src)` tạo memory, `decode(tgt, memory)` tạo hidden state, `project(hidden)` cho điểm của từng token trong từ vựng. |

Xem cách ghép các layer trong [encoder_block.py](modules/encoder_block.py), [decoder_block.py](modules/decoder_block.py), [encoder.py](encoder.py), [decoder.py](decoder.py) và [model.py](model.py).

## Dữ liệu train, validation và test

Mỗi dòng JSONL thô là một mẫu WebNLG. Trong file thô, `input` chứa các bộ ba và `target` chứa câu tiếng Anh. Hàm `prepare_webnlg_dataset()` **đảo chiều** cho bài toán Text2KG. Câu đã làm sạch trở thành nguồn cho encoder, còn các bộ ba được ghép bằng ` ; ` thành chuỗi đích. [Mã chuẩn bị dữ liệu](../../data/prepare.py)

| Tập dữ liệu đầy đủ | Số mẫu trong repo | Cách sử dụng |
|---|---:|---|
| [Train](../../../data/raw/train.jsonl) | 35.426 | Học tokenizer từ cả câu và chuỗi bộ ba, sau đó xáo trộn các mẫu để huấn luyện trọng số mô hình. |
| [Validation](../../../data/raw/validation.jsonl) | 1.667 | Dùng tokenizer đã học trên train. Tính loss trên toàn tập sau mỗi epoch và lưu checkpoint có validation loss thấp nhất. |
| [Test](../../../data/raw/test.jsonl) | 1.779 | Sau huấn luyện, nạp checkpoint tốt nhất và sinh dự đoán bằng greedy decoding. Mặc định chọn 10 mẫu với seed 42 để ghi câu nguồn, đáp án tham chiếu và dự đoán vào `evaluation.jsonl`. |

**Ví dụ thực tế sau bước chuẩn bị** (số dòng tính từ 1)

| Tập và dòng | Câu nguồn → encoder | Chuỗi bộ ba đích → decoder |
|---|---|---|
| Train, dòng 2 | Aarhus Airport serves the city of Aarhus, Denmark. | `Aarhus_Airport \| cityServed \| "Aarhus, Denmark"` |
| Validation, dòng 1 | The leader of Aarhus is Jacob Bundsgaard. | `Aarhus \| leader \| Jacob_Bundsgaard` |
| Test, dòng 2 | Nie Haisheng, born on October 13, 1964, worked as a fighter pilot. | `Nie_Haisheng \| birthDate \| 1964-10-13 ; Nie_Haisheng \| occupation \| Fighter_pilot` |

## Từ một mẫu đến một batch

Sau khi tokenizer mã hóa câu thành các ID `s₁ … sₙ` và chuỗi bộ ba thành `g₁ … gₘ`, dataset tạo ba tensor. ID đặc biệt là `PAD=0`, `BOS=1`, `EOS=2` và `UNK=3`.

| Tensor | Một mẫu trước padding | Shape sau `collate_batch()` |
|---|---|---|
| `src` | `[BOS, s₁, …, sₙ, EOS]` | `(B, S)` |
| `tgt` | `[BOS, g₁, …, gₘ]` | `(B, T)` |
| `labels` | `[g₁, …, gₘ, EOS]` | `(B, T)` |

Batch được thêm `PAD` ở bên phải. Ở vị trí decoder nhận `BOS`, nhãn cần dự đoán là `g₁`. Ở vị trí decoder nhận `gₘ`, nhãn là `EOS`. Khi tính cross-entropy, code đưa logits về `(B × T, V)`, đưa labels về `(B × T,)` và bỏ qua các nhãn `PAD`. [dataset.py](dataset.py) · [train.py](train.py)

**Ví dụ shape đã kiểm tra với dòng 1 và 5 của tập train**, dùng tokenizer học trên toàn tập train và cấu hình mặc định.

| Tensor | Shape thực tế | Ý nghĩa |
|---|---|---|
| `src` | `(2, 16)` | Hai câu nguồn dài 12 và 16 token sau khi thêm BOS/EOS. |
| `tgt`, `labels` | `(2, 12)` | Hai đầu vào decoder dài 12 và 10 token trước padding. |
| `memory` | `(2, 16, 128)` | Mỗi vị trí nguồn có một vector 128 chiều. |
| Điểm cross-attention | `(2, 4, 12, 16)` | Mỗi trong 4 head so sánh 12 vị trí đích với 16 vị trí nguồn. |
| Hidden state của decoder | `(2, 12, 128)` | Mỗi vị trí đích nhận một vector 128 chiều. |
| Logits | `(2, 12, 4096)` | Với mỗi mẫu, decoder dự đoán trên 4.096 token ở từng vị trí trong 12 vị trí đích. |
