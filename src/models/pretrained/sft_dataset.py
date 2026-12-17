from src.models.pretrained.prompt import SYSTEM_PROMPT

def tokenize_example(example, tokenizer, max_length=384):
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["input"]},
    ]

    full_messages = prompt_messages + [
        {"role": "assistant", "content": example["target"]},
    ]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens = False
    )['input_ids']

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
    )['input_ids']


    assert full_ids[:len(prompt_ids)] == prompt_ids, "Prompt và full không khớp prefix"

    prompt_len = len(prompt_ids)
    if prompt_len >= max_length:
        raise ValueError(
            f"Prompt uses {prompt_len} tokens, leaving no room for the target "
            f"within max_length={max_length}"
        )
    labels = [-100] * prompt_len + full_ids[prompt_len:] #Chỉ tính loss trên phần câu trả lời
    was_truncated = len(full_ids) > max_length

    full_ids = full_ids[:max_length]
    labels = labels[:max_length]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "_was_truncated": was_truncated,
    }

def apply_tokenizer(dataset, tokenizer, max_length=384):
    tokenized = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
        remove_columns=dataset.column_names,
    )
    truncated_count = sum(tokenized["_was_truncated"])
    print(
        f"SFT rows truncated at max_length={max_length}: "
        f"{truncated_count}/{len(tokenized)}"
    )
    return tokenized.remove_columns("_was_truncated")
