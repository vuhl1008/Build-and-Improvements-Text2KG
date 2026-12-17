# Build-and-Improvements-Text2KG

## Chạy pipeline pretrained SFT và DPO

Chạy các lệnh theo thứ tự từ thư mục gốc repo:

```bash
pip install -r requirements.txt
python scripts/download_assets.py
python scripts/prepare_data_sft.py
python scripts/run_train_sft.py
python scripts/run_predict.py
python scripts/run_evaluate.py --stage sft
python scripts/prepare_data_dpo.py
python scripts/run_train_dpo.py
python scripts/run_predict_dpo.py
python scripts/run_evaluate.py --stage dpo
```

`run_predict.py` lưu dự đoán SFT tại `outputs/prediction/prediction_sft.jsonl` và tạo candidates cho DPO. `prepare_data_dpo.py` dùng ngưỡng trong `configs/dpo.yaml` để tạo pairs trong `data/dpo_dataset/pairs/`.

`run_predict_dpo.py` lưu dự đoán DPO tại `outputs/prediction_dpo/prediction_dpo.jsonl`. Evaluate lưu metrics cạnh prediction, lần lượt là `metrics_sft.jsonl` và `metrics_dpo.jsonl`.

Có thể chạy SFT trên hai GPU bằng:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 scripts/run_train_sft.py
```
Chạy scripts/prepare_data.py để làm sạch dữ liệu và lưu vào processed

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
