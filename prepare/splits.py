import gzip
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 43


def node_counts(bundle):
    names = ("amazon-computers", "amazon-photo", "ogbn-products")
    counts = {name: len(json.loads(bundle.read(name + "/category.json"))) for name in names}
    with gzip.GzipFile(fileobj=bundle.open("ogbn_arxiv/raw/node-label.csv.gz")) as labels:
        counts["ogbn-arxiv"] = sum(1 for line in labels if line.strip().isdigit())
    with bundle.open("PubMed_orig/data/Pubmed-Diabetes.NODE.paper.tab") as labels:
        counts["pubmed"] = sum(1 for line in labels if line.split(b"\t", 1)[0].isdigit())
    return counts


def main():
    output = ROOT / "data/new-splits"
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "data/TAG-dataset-all_text.zip") as bundle:
        counts = node_counts(bundle)
    for name, count in counts.items():
        train_size = count // 100
        chosen = random.Random(f"graph-r1|{name}|{SEED}").sample(range(count), train_size + 5000)
        split = dict(dataset=name, seed=SEED, node_count=count, id_format="zero_based_raw_row",
                     train_ids=chosen[:train_size], test_ids=chosen[train_size:])
        artifact = output / (name + ".json")
        payload = json.dumps(split, ensure_ascii=False, separators=(",", ":")) + "\n"
        if artifact.exists():
            if artifact.read_text() != payload:
                raise ValueError(f"Split file differs from the reproducible draw: {artifact}")
        else:
            with artifact.open("x") as file:
                file.write(payload)
        print(name, train_size, 5000)


if __name__ == "__main__":
    main()
