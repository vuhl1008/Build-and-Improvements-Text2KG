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
