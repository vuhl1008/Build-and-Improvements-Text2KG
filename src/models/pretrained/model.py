import torch
from torch import nn
from peft import LoraConfig
from transformers import AutoConfig, AutoTokenizer


def _model_class(model_path):
    """Select the Transformers auto class for the configured backbone."""
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    if config.model_type in {"qwen3_5", "qwen3_5_text"}:
        try:
            from transformers import AutoModelForMultimodalLM
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3.5 requires a recent Transformers build exposing "
                "AutoModelForMultimodalLM. Install the current Transformers "
                "main branch, then restart the notebook kernel."
            ) from exc
        return AutoModelForMultimodalLM, True
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM, False


def set_use_cache(model, enabled):
    configs = [model.config]
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        configs.append(text_config)
    get_text_config = getattr(model.config, "get_text_config", None)
    if callable(get_text_config):
        configs.append(get_text_config())
    for config in configs:
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = enabled


def load_base_model(model_path, torch_dtype="float16", use_kernels=False):
    dtype = getattr(torch, torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_class, is_qwen35 = _model_class(model_path)
    model_kwargs = {"dtype": dtype}
    if is_qwen35:
        model_kwargs["use_kernels"] = use_kernels
        print(f"Loading Qwen3.5 with use_kernels={use_kernels}")
        if not use_kernels and torch.cuda.is_available():
            torch.backends.cudnn.enabled = False
            print("Disabled cuDNN for Qwen3.5 reference convolution compatibility")
    model = model_class.from_pretrained(model_path, **model_kwargs)
    set_use_cache(model, True)
    return tokenizer, model


def build_lora_config(config, model=None):
    target_modules = config["target_modules"]
    if model is not None and model.config.model_type in {"qwen3_5", "qwen3_5_text"}:
        available = [
            name for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
            and "language_model" in name
            and any(name == suffix or name.endswith("." + suffix) for suffix in target_modules)
        ]
        found = {name.rsplit(".", 1)[-1] for name in available}
        missing = sorted(set(target_modules) - found)
        if missing:
            raise ValueError(
                "These configured Qwen3.5 LoRA targets were not found in the "
                f"language model: {missing}. Available target modules: {sorted(found)}"
            )
        target_modules = available
    return LoraConfig(
        r=config["r"],
        lora_alpha=config["alpha"],
        lora_dropout=config["dropout"],
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )

