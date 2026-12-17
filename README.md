# Build-and-Improvements-Text2KG

## Chạy pipeline pretrained SFT

Chạy theo thứ tự từ thư mục gốc repo:

```bash
pip install -r requirements-qwen35.txt
pip install --no-cache-dir -r requirements-qwen35-vllm.txt
python scripts/download_assets.py
python scripts/prepare_data_sft.py
python scripts/run_train_sft.py
python scripts/run_predict.py
python scripts/run_evaluate.py
```

Dự đoán SFT được lưu tại `outputs/prediction_qwen35/prediction_sft.jsonl`; metrics nằm cạnh tệp đó.

Để thử self-consistency và chọn ngưỡng biểu quyết triple trên validation, chạy:

```bash
python self_consistency_validation.py
```

Mặc định script sinh 5 candidate cho mỗi mẫu, so sánh các ngưỡng vote `k=1..5` với greedy baseline, và lưu toàn bộ kết quả trong `outputs/self_consistency_qwen35/validation/`. Có thể chạy nhanh một phần validation bằng `--max-examples 10`.

Sau khi chọn `selected_threshold` trong validation `summary.json`, áp dụng ngưỡng đó trên test (giữ nguyên số mẫu và sampling settings):

```bash
python self_consistency_validation.py --split test --threshold 2
```

Thay `2` bằng ngưỡng validation thực tế. Chế độ test chỉ chạy ngưỡng đã chọn, không quét lại `k`.

Notebook Kaggle tự chạy hai bước trên, không train lại: [self_consistency_qwen35_kaggle.ipynb](notebooks/self_consistency_qwen35_kaggle.ipynb).

Có thể chạy SFT trên hai GPU bằng:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 scripts/run_train_sft.py
```

Chạy `scripts/prepare_data.py` để làm sạch dữ liệu của nhánh Transformer base.

## Thời gian chạy và số token trên WebNLG

Mỗi lượt trong bảng giải mã toàn bộ 1.779 mẫu test bằng một chế độ. Thời gian và token đầu ra được cộng theo số lượt chạy, kể cả khi các chế độ cho kết quả giống nhau.

| Báo cáo | Số lượt test | Thời gian giải mã (giây) | Tổng token đầu ra |
|---|---:|---:|---:|
| [Baseline Colab, Greedy và Beam 3](src/models/transformer/normal_transformer/README.md) | 2 | 407,28 | 177.541 |
| [Transformer cải tiến, `result_hung`](result_hung/eval_improved.json) | 3 | 2.698,21 | 263.874 |
| [Transformer cải tiến, γ = 4](hung_result_2/eval_all_5_modes_g4.json) | 5 | ≈ 4.117 | ≈ 438.300 |
| [Transformer cải tiến, γ = 6](hung_result_2/eval_spec_g6.json) | 3 | ≈ 2.482 | ≈ 263.000 |
| **Tổng** | **13** | **≈ 9.704** | **≈ 1.142.700** |

**Baseline** mất 54 phút 18 giây huấn luyện và 7 phút 9 giây đánh giá, gồm cả thời gian giải mã. Số token đầu ra được đếm lại từ văn bản dự đoán bằng tokenizer của lượt chạy.

**Transformer cải tiến** có hai đợt đo riêng. Ký hiệu ≈ chỉ số liệu ước tính từ độ trễ và tốc độ đã làm tròn. [Báo cáo chi tiết](explain/README.md) trình bày thời gian, token/giây và chất lượng của từng chế độ. Hai tệp lịch sử huấn luyện của mô hình cải tiến và mô hình draft chỉ ghi loss và learning rate theo epoch, nên chưa có thời gian huấn luyện tương ứng.

Tổng thời gian giải mã của 13 lượt test là khoảng **2 giờ 41 phút 44 giây**. Baseline chạy theo batch 8, còn mô hình cải tiến giải mã từng mẫu, nên chênh lệch tốc độ còn phụ thuộc vào cách chạy.
