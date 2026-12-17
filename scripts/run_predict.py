import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_sft import load_raw_splits
from src.models.pretrained.loading import download_model
from src.models.pretrained.predict import (
    generate_for_eval,
    generate_for_dpo,
    load_inference_model,
)
from src.utils.config import load_config
from vllm.lora.request import LoRARequest

def main():
   #Load config
   config = load_config(PROJECT_ROOT/"configs/fine_tuning.yaml")
   t, d = config['training'], config['dataset']

   # Base model and SFT adapter
   model_path = download_model(config["model"])
   lora_path = PROJECT_ROOT / t["output_dir"] / "final_adapter_sft"
   model, tokenizer = load_inference_model(
       model_path,
       lora_path,
       config,
   )
   lora_request = LoRARequest("text2kg-sft", 1, str(lora_path))

   #Load dataset
   dataset = load_raw_splits(PROJECT_ROOT / d["processed_dir"])
   train, val, test = d['splits']
   train_set, val_set, test_set = dataset[train], dataset[val], dataset[test] 

   #Lấy đường dẫn cho các output
   eval_dir = PROJECT_ROOT / d['results'] #Output của SFT dùng để đánh giá baseline
   dpo_data_dir = PROJECT_ROOT / d['dpo_data']
   dpo_candidates_dir = dpo_data_dir/'candidates'

   eval_dir.mkdir(parents=True, exist_ok=True)
   dpo_candidates_dir.mkdir(parents=True, exist_ok=True)

   #Dự đoán greedy cho SFT
   pred = generate_for_eval(
       model, tokenizer, test_set,
       max_tokens=config["generation"]["max_tokens"],
       lora_request=lora_request,
   )
   pred.to_json(
       str(eval_dir/"prediction_sft.jsonl"),
        orient="records",
        lines=True,
        force_ascii=False
   )

   #Sinh dữ liệu cho DPO
   dpo_train = generate_for_dpo(
       model, tokenizer, train_set,
       num_ans=config["generation"]["num_ans"],
       temperature=config["generation"]["temperature"][1],
       top_p=config["generation"]["top_p"],
       max_tokens=config["generation"]["max_tokens"],
       lora_request=lora_request,
   )
   dpo_train.to_json(
       str(dpo_candidates_dir/"train.jsonl"),
       orient="records",
       lines = True,
       force_ascii = False
   )

   dpo_val = generate_for_dpo(
       model, tokenizer, val_set,
       num_ans=config["generation"]["num_ans"],
       temperature=config["generation"]["temperature"][1],
       top_p=config["generation"]["top_p"],
       max_tokens=config["generation"]["max_tokens"],
       lora_request=lora_request,
   )
   dpo_val.to_json(
       str(dpo_candidates_dir/"val.jsonl"),
        orient="records",
        lines = True,
        force_ascii = False
   )

if __name__ == "__main__":
    main()
