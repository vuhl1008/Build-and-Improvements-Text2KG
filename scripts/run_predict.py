import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pretrained.loading import download_model
from src.data.prepare_sft import load_raw_splits
from src.models.pretrained.predict import generate_for_eval, load_llm, generate_for_dpo
from src.utils.config import load_config
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest

def main():
   #Load config
   config = load_config(PROJECT_ROOT/"configs/fine_tuning.yaml")
   t, d = config['training'], config['dataset']

   #Model and tokenizer
   model_path = download_model(config["model"])

   #Lora
   lora_path = PROJECT_ROOT / t["output_dir"] / "final_adapter_sft"
   tokenizer = AutoTokenizer.from_pretrained(lora_path)
   lora = LoRARequest("text2kg-sft", 1, str(lora_path))

   #Load inference engine
   llm = load_llm(model_path, config)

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
   pred = generate_for_eval(llm, tokenizer, lora, test_set, config)
   pred.to_json(
       str(eval_dir/"prediction_sft.jsonl"),
        orient="records",
        lines=True,
        force_ascii=False
   )

   #Sinh dữ liệu cho DPO
   dpo_train = generate_for_dpo(llm, tokenizer, lora, train_set, config)
   dpo_train.to_json(
       str(dpo_candidates_dir/"train.jsonl"),
       orient="records",
       lines = True,
       force_ascii = False
   )

   dpo_val = generate_for_dpo(llm, tokenizer, lora, val_set, config)
   dpo_val.to_json(
       str(dpo_candidates_dir/"val.jsonl"),
        orient="records",
        lines = True,
        force_ascii = False
   )

if __name__ == "__main__":
    main()
