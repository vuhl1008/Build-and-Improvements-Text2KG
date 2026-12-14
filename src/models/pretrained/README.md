# Build-and-Improvements-Text2KG

## Chạy lần lươtj toàn bộ , chạy trên cell Kaggle thì thêm dấu ! ở trước

```bash
pip install -r requirements.txt
python scripts/download_assets.py
python scripts/prepare_data_sft.py
python scripts/run_train_sft.py
python scripts/run_predict.py
python scripts/run_evaluate.py
python scripts/prepare_data_dpo.py
python scripts/run_train_dpo.py
python scripts/run_predict_dpo.py
python scripts/run_evaluate.py --stage  #sft
python scripts/run_evaluate.py --stage  #dpo
'''

Các lệnh cần chạy theo thứ tự. Bước tạo DPO pairs dùng candidates do `run_predict.py` sinh ra. Đổi ngưỡng lọc trong `configs/dpo.yaml` rồi chạy lại `prepare_data_dpo.py` trước khi train DPO.
