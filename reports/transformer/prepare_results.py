"""Regenerate loss coordinates and check the WebNLG results from the repository root."""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.data.prepare_sft import prepare_webnlg_example
from src.models.transformer.evaluate import parse_triples, compute_kg_metrics
from src.models.transformer.error_analysis import classify_example_errors

BASE = ROOT / "src/models/transformer/normal_transformer/best/run-01"

def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def rows(path):
    with (ROOT / path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

histories = {
    "Base": read(BASE / "training.json")["epochs"],
    "Target": read("hung_result_1/history_improved.json"),
}
with (HERE / "loss.tex").open("w", encoding="utf-8") as out:
    for name, history in histories.items():
        best = min(history, key=lambda r: r["validation_loss"])
        print(name, len(history), best)
        for field, suffix in [("train_loss", "Train"), ("validation_loss", "Val")]:
            coords = " ".join(f"({r['epoch']},{r[field]:.7f})" for r in history)
            out.write("\\def\\loss" + name + suffix + "{" + coords + "}\n")

for split in ("train", "validation", "test"):
    data = rows(f"data/raw/{split}.jsonl")
    domains = {r["category"] for r in data}
    ref = [parse_triples(prepare_webnlg_example(r)["target"])[0] for r in data]
    if split == "train":
        known_domains = domains
        known = set.union(*ref)
        predicates = {p for _,p,_ in known}
    print(split, len(data), len(domains), Counter(min(len(g),3) for g in ref),
          sum(map(len,ref)), len(set(map(frozenset,ref))), domains-known_domains,
          sum(r["category"] not in known_domains for r in data),
          sum(any(p not in predicates for _,p,_ in g) for g in ref),
          sum(len(g & known) for g in ref)/sum(map(len,ref)))

for mode in ("greedy", "beam3"):
    run = BASE / f"test-{mode}-max512"
    preds = rows(str(run)+"-predictions.jsonl")
    assert len(preds) == len(ref)
    groups = defaultdict(list)
    errors = Counter()
    for r,g in zip(preds,ref):
        assert g == parse_triples(r["reference"])[0]
        errors.update(classify_example_errors(r["prediction"], r["reference"], predicates)["categories"])
        groups["all"].append(r)
        groups["seen" if r["domain"] in known_domains else "new"].append(r)
        if len(g)>1:
            pairs = list(combinations(g,2))
            shared = any({s,o} & {a,b} for (s,_,o),(a,_,b) in pairs)
            repeated = any(s==a and o==b for (s,_,o),(a,_,b) in pairs)
            groups["shared" if shared else "disjoint"].append(r)
            groups[str(min(3,len(g)))+("-same-subject" if len({s for s,_,_ in g})<len(g) else "-diff")].append(r)
            if repeated:
                groups["same-pair"].append(r)
    print(mode,errors)
    for k,ls in groups.items():
        m=compute_kg_metrics([r["prediction"] for r in ls],[r["reference"] for r in ls])["overall"]
        if k=="all":
            assert m==read(str(run)+".json")["metrics"]["overall"]
        print(k,len(ls),*(round(100*m[v],2) for v in ("micro_f1","exact_set_accuracy","unparseable_rate")))
print("Improved", read("hung_result_2/error_analysis_test.json")["overall_error_counts"])
