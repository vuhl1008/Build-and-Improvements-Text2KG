import json
import os
import platform
from itertools import islice
from pathlib import Path

import psutil
import torch

from src.data.prepare_sft import iter_raw_rows, prepare_webnlg_example


def load_split(raw_dir, split, limit=None):
    """One raw WebNLG row is one document. Preserve category and literal punctuation."""
    path = Path(raw_dir) / f"{split}.jsonl"
    rows = [
        {**prepare_webnlg_example(raw), "id": raw.get("gem_id", i), "domain": raw["category"]}
        for i, raw in enumerate(islice(iter_raw_rows(path), limit), start=1)
    ]
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def lengths(dataset):
    return {
        "documents": len(dataset),
        "max_source_tokens_with_bos_eos": max(len(src) for src, _ in dataset.pairs),
        "max_target_tokens_with_eos": max(len(tgt) - 1 for _, tgt in dataset.pairs),
    }


def hardware(device):
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    info = {
        "device": str(device), "cpu": cpu, "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(), "ram_bytes": psutil.virtual_memory().total,
        "os": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
    }
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        info.update(gpu=gpu.name, vram_bytes=gpu.total_memory, cuda=torch.version.cuda)
    return info


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(path)
