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
    config = load_config(PROJECT_ROOT / "configs/fine_tuning.yaml")
    training, dataset_config = config["training"], config["dataset"]

    model_path = download_model(config["model"])
    adapter_path = PROJECT_ROOT / training["output_dir"] / "final_adapter_sft"
    model, tokenizer = load_inference_model(model_path, adapter_path, config)
    lora_request = LoRARequest("text2kg-sft", 1, str(adapter_path))

    test_name = dataset_config["splits"][2]
    test_set = load_raw_splits(
        PROJECT_ROOT / dataset_config["processed_dir"], splits=(test_name,)
    )[test_name]
    prediction = generate_for_eval(
        model,
        tokenizer,
        test_set,
        max_tokens=config["generation"]["max_tokens"],
        lora_request=lora_request,
    )

    output_dir = PROJECT_ROOT / dataset_config["results"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "prediction_sft.jsonl"
    prediction.to_json(str(output_path), orient="records", lines=True, force_ascii=False)
    print(f"SFT predictions saved to: {output_path}")


if __name__ == "__main__":
    main()
