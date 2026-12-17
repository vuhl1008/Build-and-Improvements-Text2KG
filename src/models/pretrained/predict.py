from datasets import Dataset
from vllm import LLM, SamplingParams

from src.models.pretrained.prompt import SYSTEM_PROMPT


def build_prompt(text, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_inference_model(base_model_path, adapter_path, config):
    """Load the base model and its LoRA adapter in vLLM for inference."""
    model_config = config["model"]
    generation_config = config["generation"]
    dtype = {
        "float16": "half",
        "bfloat16": "bfloat16",
        "float32": "float32",
    }.get(model_config.get("torch_dtype", "float16"), "half")

    llm = LLM(
        model=str(base_model_path),
        tokenizer=str(adapter_path),
        enable_lora=True,
        max_lora_rank=generation_config.get("max_lora_rank", 8),
        max_loras=1,
        gpu_memory_utilization=generation_config.get("gpu_memory_utilization", 0.8),
        max_model_len=generation_config.get("max_model_len", 1024),
        dtype=dtype,
        language_model_only=True,
    )
    return llm, llm.get_tokenizer()


def _stop_token_ids(tokenizer):
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return [
        token_id
        for token_id in {tokenizer.eos_token_id, im_end_id}
        if token_id is not None
    ]


def generate_for_eval(
    llm,
    tokenizer,
    texts,
    max_tokens=256,
    lora_request=None,
):
    prompts = [build_prompt(text, tokenizer) for text in texts["input"]]
    params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        stop_token_ids=_stop_token_ids(tokenizer),
    )
    outputs = llm.generate(prompts, params, lora_request=lora_request)
    return Dataset.from_dict({
        "input": texts["input"],
        "target": texts["target"],
        "predict": [output.outputs[0].text.strip() for output in outputs],
    })


def generate_for_dpo(
    llm,
    tokenizer,
    texts,
    num_ans=3,
    temperature=0.8,
    top_p=0.9,
    max_tokens=256,
    lora_request=None,
):
    prompts = [build_prompt(text, tokenizer) for text in texts["input"]]
    params = SamplingParams(
        n=num_ans,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop_token_ids=_stop_token_ids(tokenizer),
    )
    outputs = llm.generate(prompts, params, lora_request=lora_request)
    return Dataset.from_dict({
        "input": texts["input"],
        "target": texts["target"],
        "predict": [
            [candidate.text.strip() for candidate in output.outputs]
            for output in outputs
        ],
    })
