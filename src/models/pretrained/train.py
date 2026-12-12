import torch
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import get_peft_model

from src.data.prepare import load_raw_splits
from src.models.pretrained.dataset import apply_tokenizer
from src.models.pretrained.loading import download_model
from src.models.pretrained.model import build_lora_config, load_base_model


def train(config):
    if config["model"].get("require_cuda", False) and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this training configuration")

    # Model
    model_path = download_model(config["model"])
    tokenizer, base_model = load_base_model(
        model_path, config["model"].get("torch_dtype", "float16")
    )

    # Gắn LoRA trước khi đưa vào Trainer 
    model = get_peft_model(base_model, build_lora_config(config["lora"]))
    model.print_trainable_parameters()

    # Data
    max_length = config["training"]["max_length"]
    dataset = load_raw_splits(config["dataset"]["processed_dir"])
    tok_splits = {
        split: apply_tokenizer(rows, tokenizer, max_length=max_length)
        for split, rows in dataset.items()
    }
    train_name, val_name = config["dataset"]["splits"][0], config["dataset"]["splits"][1]
    train_data = tok_splits[train_name]
    validation_data = tok_splits[val_name]
    print(f"Số mẫu train sau khi lọc: {len(train_data)}, val: {len(validation_data)}")

    # Collator
    tokenizer.padding_side = "right"
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
    )

    # Training args
    training_args = TrainingArguments(
        output_dir=config["training"]["output_dir_sft"],
        learning_rate=config["training"]["learning_rate"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        logging_steps=config["training"]["logging_steps"],
        eval_strategy=config["training"]["eval_strategy"],
        save_strategy=config["training"]["save_strategy"],
        group_by_length=config["training"].get("group_by_length", True),
        report_to=[],
        fp16=True,
        gradient_checkpointing=config["training"]["gradient_checkpointing"],
        seed=config["training"]["seed"],
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=collator,
    )

    #Train
    trainer.train()
    trainer.save_model(config["training"]["output_dir_sft"])
    tokenizer.save_pretrained(config["training"]["output_dir_sft"])
    return trainer