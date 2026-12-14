import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer
from trl import DPOConfig, DPOTrainer

from src.models.pretrained.dpo_dataset import load_dpo_dataset
from src.models.pretrained.loading import download_model
from src.models.pretrained.model import load_base_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def train(sft_config, dpo_config):
    """Continue training the final SFT LoRA adapter with DPO."""
    sft_training = sft_config["training"]
    dpo_training = dpo_config["training"]

    data_dir = PROJECT_ROOT / dpo_config["dataset"]["data_dir"]
    pairs_dir = data_dir / "pairs"
    train_dataset = load_dpo_dataset(pairs_dir / "train.jsonl")
    eval_dataset = load_dpo_dataset(pairs_dir / "val.jsonl")

    sft_adapter = (
        PROJECT_ROOT / sft_training["output_dir"] / "final_adapter_sft"
    )
    if not sft_adapter.is_dir():
        raise FileNotFoundError(f"SFT adapter not found: {sft_adapter}")

    if sft_config["model"].get("require_cuda", False) and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this DPO configuration")

    # Reuse the tokenizer saved by SFT; DPOTrainer applies its chat template.
    tokenizer = AutoTokenizer.from_pretrained(sft_adapter)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_path = download_model(sft_config["model"])
    _, base_model = load_base_model(
        model_path, sft_config["model"].get("torch_dtype", "float16")
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(
        base_model,
        str(sft_adapter),
        is_trainable=True,
    )

    output_dir = PROJECT_ROOT / dpo_training["output_dir"]
    checkpoint_dir = output_dir / "checkpoints_dpo"
    final_dir = output_dir / "final_adapter_dpo"
    log_dir = output_dir / "logs_dpo"
    log_dir.mkdir(parents=True, exist_ok=True)

    training_args = DPOConfig(
        output_dir=str(checkpoint_dir),
        beta=dpo_training["beta"],
        loss_type=dpo_training.get("loss_type", "sigmoid"),
        max_length=dpo_training["max_length"],
        learning_rate=dpo_training["learning_rate"],
        num_train_epochs=dpo_training["num_train_epochs"],
        per_device_train_batch_size=dpo_training["per_device_train_batch_size"],
        per_device_eval_batch_size=dpo_training["per_device_eval_batch_size"],
        gradient_accumulation_steps=dpo_training["gradient_accumulation_steps"],
        logging_steps=dpo_training["logging_steps"],
        eval_strategy=dpo_training["eval_strategy"],
        save_strategy=dpo_training["save_strategy"],
        gradient_checkpointing=dpo_training["gradient_checkpointing"],
        fp16=True,
        bf16=False,
        report_to=[],
        seed=dpo_training["seed"],
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    if trainer.is_world_process_zero():
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        log_path = log_dir / "training_log.jsonl"
        with log_path.open("w", encoding="utf-8") as file:
            for log in trainer.state.log_history:
                file.write(json.dumps(log, ensure_ascii=False) + "\n")
        print(f"DPO training logs saved to: {log_path}")

    return trainer
