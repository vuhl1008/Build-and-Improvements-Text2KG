import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_sft import load_raw_splits
from src.models.pretrained.loading import download_model
from src.models.pretrained.predict import generate_for_eval, load_inference_model
from src.utils.config import load_config
from vllm.lora.request import LoRARequest


def main():
    sft_config = load_config(PROJECT_ROOT / "configs/fine_tuning.yaml")
    dpo_config = load_config(PROJECT_ROOT / "configs/dpo.yaml")

    adapter_path = (
        PROJECT_ROOT
        / dpo_config["training"]["output_dir"]
        / "final_adapter_dpo"
    )
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"DPO adapter not found: {adapter_path}")

    model, tokenizer = load_inference_model(
        download_model(sft_config["model"]),
        adapter_path,
        sft_config,
    )
    lora_request = LoRARequest("text2kg-dpo", 2, str(adapter_path))

    test_name = sft_config["dataset"]["splits"][2]
    processed_dir = PROJECT_ROOT / sft_config["dataset"]["processed_dir"]
    dataset = load_raw_splits(processed_dir, splits=(test_name,))
    predictions = generate_for_eval(
        model,
        tokenizer,
        dataset[test_name],
        max_tokens=sft_config["generation"]["max_tokens"],
        lora_request=lora_request,
    )

    prediction_dir = PROJECT_ROOT / "outputs/prediction_qwen35_dpo"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir / "prediction_dpo.jsonl"
    predictions.to_json(
        str(prediction_path),
        orient="records",
        lines=True,
        force_ascii=False,
    )
    print(f"DPO predictions saved to: {prediction_path}")


if __name__ == "__main__":
    main()
