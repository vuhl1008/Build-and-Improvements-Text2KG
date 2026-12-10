import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pretrained.loading import download_model
from src.models.pretrained.model import load_base_model
from src.data.prepare import load_raw_splits
from src.models.pretrained.predict import generate_for_eval, load_llm, generate_for_dpo
from src.utils.config import load_config


def main():
   #Load config
   t, d = config['training'], config['dataset']
   config = load_config(PROJECT_ROOT/"configs/fine_tuning.yaml")

   #Model and tokenizer
   model_path = download_model(config)
   tokenizer, base_model = load_base_model(model_path)

   #Lora
   lora = t['output_dir_sft']

   #Load inference engine
   llm = load_llm(base_model, config)

   #Load dataset
   dataset = load_raw_splits(d["processed_dir"])
   train, val, test = d['splits']
   train_set, val_set, test_set = dataset[train], dataset[val], dataset[test] 

   #Lấy đường dẫn cho các output
   eval_dir = Path(d['results']) #Output của SFT dùng để đánh giá baseline
   dpo_candidates_dir = Path(d['dpo_data'][0]) #Sinh dữ liệu cho DPO

   eval_dir.mkdir(parents=True, exist_ok=True)
   dpo_candidates_dir.mkdir(parents=True, exist_ok=True)

   #Dự đoán greedy cho SFT
   pred = generate_for_eval(llm, tokenizer, lora, test_set, config)
   pred.to_json(
       "eval_dir/predict.jsonl",
        orient="records",
        lines=True,
        force_ascii=False
   )

   #Sinh dữ liệu cho DPO
   dpo_train = generate_for_dpo(llm, tokenizer, lora, train_set, config)
   dpo_train.to_json(
       "dpo_candidates_dir/train.jsonl",
       orient="records",
       lines = True,
       force_ascii = False
   )

   dpo_val = generate_for_dpo(llm, tokenizer, lora, train_set, config)
   dpo_val.to_json(
       "dpo_candidates_dir/val.jsonl",
        orient="records",
        lines = True,
        force_ascii = False
   )


if __name__ == "__main__":
    main()
