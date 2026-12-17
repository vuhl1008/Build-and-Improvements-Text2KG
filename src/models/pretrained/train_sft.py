import torch
import json
import inspect
from pathlib import Path
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import get_peft_model

from src.data.prepare_sft import load_raw_splits
from src.models.pretrained.sft_dataset import apply_tokenizer
from src.models.pretrained.loading import download_model
from src.models.pretrained.model import build_lora_config, load_base_model, set_use_cache

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def train(config):
    t = config['training']
    d = config['dataset']
    output_dir = PROJECT_ROOT / t['output_dir']

    #Checkpoints dir
    checkpoint_dir = output_dir/'checkpoints_sft'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    #Final adapter dir
    final_dir = output_dir/'final_adapter_sft'
    final_dir.mkdir(parents=True, exist_ok=True)

    #Logging dir
    log_dir = output_dir/'logs_sft'
    log_dir.mkdir(parents=True, exist_ok=True)


    if config["model"].get("require_cuda", False) and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this training configuration")

    # Model
    model_path = download_model(config["model"])
    tokenizer, base_model = load_base_model(
        model_path,
        config["model"].get("torch_dtype", "float16"),
        use_kernels=config["model"].get("use_kernels", False),
    )
    set_use_cache(base_model, False)

    # Gắn LoRA trước khi đưa vào Trainer 
    model = get_peft_model(base_model, build_lora_config(config["lora"], base_model))
    model.print_trainable_parameters()

    # Data
    max_length = t["max_length"]
    dataset = load_raw_splits(PROJECT_ROOT / d["processed_dir"])
    tok_splits = {
        split: apply_tokenizer(rows, tokenizer, max_length=max_length)
        for split, rows in dataset.items()
    }
    train_name, val_name = d["splits"][0], d["splits"][1]
    train_data = tok_splits[train_name]
    validation_data = tok_splits[val_name]
    print(f"Số mẫu train sau khi lọc: {len(train_data)}, val: {len(validation_data)}")

    # Collator
    tokenizer.padding_side = "right" #Padding bên phải
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100 #Không tính loss trên padding token
    )

    # Training args
    training_options = dict(
        output_dir=checkpoint_dir,
        learning_rate=t["learning_rate"],
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        logging_steps=t["logging_steps"],
        eval_strategy=t["eval_strategy"],
        save_strategy=t["save_strategy"],
        report_to=[],
        fp16=True,
        gradient_checkpointing=t["gradient_checkpointing"],
        seed=t["seed"],
    )
    group_by_length = t.get("group_by_length", True)
    training_argument_names = inspect.signature(TrainingArguments).parameters
    if "train_sampling_strategy" in training_argument_names:
        training_options["train_sampling_strategy"] = (
            "group_by_length" if group_by_length else "random"
        )
    else:
        training_options["group_by_length"] = group_by_length
    training_args = TrainingArguments(**training_options)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=collator,
    )

    # Train
    trainer.train()

    # Save shared artifacts once when running with distributed GPUs.
    if trainer.is_world_process_zero():
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        gpu_count = max(1, trainer.args.n_gpu)
        world_size = max(1, trainer.args.world_size)
        parallel_factor = max(gpu_count, world_size)
        metadata = {
            "train_examples": len(train_data),
            "validation_examples": len(validation_data),
            "per_device_train_batch_size": t["per_device_train_batch_size"],
            "gradient_accumulation_steps": t["gradient_accumulation_steps"],
            "parallel_factor": parallel_factor,
            "effective_global_batch_size": (
                t["per_device_train_batch_size"]
                * t["gradient_accumulation_steps"]
                * parallel_factor
            ),
        }
        (log_dir / "run_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        log_path = log_dir / "training_log.jsonl"
        with log_path.open("w", encoding="utf-8") as f:
            for log in trainer.state.log_history:
                f.write(json.dumps(log, ensure_ascii=False) + "\n")
        print(f"SFT training logs saved to: {log_path}")

    return trainer
