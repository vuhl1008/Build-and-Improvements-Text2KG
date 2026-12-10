import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.pretrained.prompt import SYSTEM_PROMPT


def load_base_model(model_path, torch_dtype="float16"):
    dtype = getattr(torch, torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    model.config.use_cache = True
    return tokenizer, model


def build_lora_config(config):
    return LoraConfig(
        r=config["r"],
        lora_alpha=config["alpha"],
        lora_dropout=config["dropout"],
        bias="none",
        target_modules=config["target_modules"],
        task_type="CAUSAL_LM",
    )


def load_adapter(base_model, adapter_path):
    return PeftModel.from_pretrained(base_model, str(adapter_path))


