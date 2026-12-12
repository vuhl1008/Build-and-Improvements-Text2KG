from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from datasets import Dataset
from src.models.pretrained.prompt import SYSTEM_PROMPT

def build_prompt(text, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

def load_llm(base_model, config):
    g = config["generation"]
    return LLM(
        model=base_model,
        enable_lora=True,
        max_lora_rank=g["max_lora_rank"],
        max_loras=g["max_loras"],
        gpu_memory_utilization=g["gpu_memory_utilization"],
        max_model_len=config["max_model_len"],
        dtype="half",
    )

def generate_for_eval(llm, tokenizer, lora, texts, config):
    g = config["generation"]
    params = SamplingParams(
        temperature=0.0,
        max_tokens=g["max_tokens"],
        stop=["<|im_end|>"],
    )
    prompts = [build_prompt(t, tokenizer) for t in texts['input']]
    outs = llm.generate(prompts, params, lora_request=lora)

    return Dataset.from_dict({
        "input": texts['input'],
        "target": texts['target'],
        "predict": [o.outputs[0].text.strip() for o in outs],
    })

def generate_for_dpo(llm, tokenizer, lora, texts, config):
    g = config["generation"]
    params = SamplingParams(
        n=g["num_ans"],
        temperature=g["temperature"][1],
        top_p=g["top_p"],
        max_tokens=g["max_tokens"],
        stop=["<|im_end|>"],
    )
    prompts = [build_prompt(t, tokenizer) for t in texts['input']]
    outs = llm.generate(prompts, params, lora_request=lora)

    return Dataset.from_dict({
        "input": texts['input'],
        "target": texts['target'],
        "predict": [[c.text.strip() for c in o.outputs] for o in outs],
    })