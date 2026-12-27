"""Write the data and model behind the demo page (docs/index.html).

The page searches the products of a few hundred test queries, so nothing shown
there was used in training. Everything runs in the visitor's browser.
"""

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
from bench_latency import export
from onnxruntime.quantization import QuantType, quantize_dynamic

from esci_rank.data import load_products
from esci_rank.spelling import TOKEN

# Shown first on the page. All are real test queries, typos included. The model loses
# to keyword match on some of them, and the page says so.
FEATURED = ["wine glasses without stem", "headphones not wireless", "large white plant pot", "tap faicet washers",
            "hot pink flats for women", "kids bike paddles", "mirroed desk", "red gloves for kids", "coffee maker not keurig",
            "lion king cups for kids", "camera body strap gimble", "coffee roaster"]
# The dataset has adult, weapon and drug products. Keep the page suitable for anyone.
BLOCKED = re.compile(r"\b(?:sex\w*|adult|erotic\w*|vibrat\w*|dildo\w*|butt|anal|penis|nipple\w*|fetish|bondage|lingerie|panty|panties|thong\w*|nude|naked|"
                     r"porn\w*|condom\w*|lube|lubricant|fuck\w*|shit\w*|bitch\w*|ass|asshole|damn|gun|guns|rifle\w*|pistol\w*|ammo|holster\w*|glock|ar|ar15|"
                     r"dab|bong\w*|weed|cannabis|cbd|marijuana|vape\w*|cigar\w*|tobacco|kill\w*|nazi|hitler|racis\w*|trump|biden|prescription|escrima|dagger\w*|sword\w*)\b", re.IGNORECASE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("docs/demo"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    test = pd.read_parquet("data/processed/test.parquet", columns=["query_id", "query", "product_id", "esci_label", "product_title"])
    test["query"] = test["query"].str.lower().str.strip()
    blocked = test["query"].str.contains(BLOCKED) | test["product_title"].str.contains(BLOCKED)
    lists = test.groupby("query").agg(size=("product_id", "size"), kinds=("esci_label", "nunique"), ids=("query_id", "nunique"),
                                      exact=("esci_label", lambda labels: (labels == "E").mean()))
    lists["blocked"] = blocked.groupby(test["query"]).any()
    # Lists that are neither all right nor all wrong, so that order matters.
    good = lists[(lists["ids"] == 1) & lists["size"].between(16, 40) & (lists["kinds"] >= 3) & lists["exact"].between(0.2, 0.7)
                 & ~lists["blocked"] & lists.index.str.fullmatch(r"[a-z' ]{5,36}")]
    missing = [q for q in FEATURED if q not in good.index]
    if missing:
        raise SystemExit(f"featured queries that do not qualify: {missing}")
    others = good.drop(FEATURED).sample(args.queries - len(FEATURED), random_state=0).index
    chosen = FEATURED + sorted(others)

    rows = test[test["query"].isin(chosen)]
    products = rows.drop_duplicates("product_id").reset_index(drop=True)
    number = {pid: i for i, pid in enumerate(products["product_id"])}
    titles = products["product_title"].tolist()
    by_query = {q: [[number[p] for p in g["product_id"]], "".join(g["esci_label"])] for q, g in rows.groupby("query")}

    # Word counts from the whole catalogue tell the spelling corrector which words are common.
    everything = load_products()["product_title"].fillna("")
    counts = Counter(token for title in everything for token in set(TOKEN.findall(title.lower())))
    here = {token for title in titles for token in TOKEN.findall(title.lower())}
    words = {w: counts[w] for w in sorted(counts) if counts[w] >= 5 and (w in here or (counts[w] >= 50 and w.isalpha() and len(w) >= 4))}
    data = {"titles": titles, "queries": [[q, *by_query[q]] for q in chosen], "featured": len(FEATURED),
            "catalogue": len(everything), "words": words}
    (args.out / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    with tempfile.TemporaryDirectory() as folder:
        export(args.model, Path(folder) / "model.onnx")
        quantize_dynamic(str(Path(folder) / "model.onnx"), str(args.out / "model.int8.onnx"), weight_type=QuantType.QInt8)
    vocab = json.loads((args.model / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    (args.out / "vocab.txt").write_text("\n".join(sorted(vocab, key=vocab.get)) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(chosen)} queries, {len(titles)} products, {len(words)} words")
    for path in sorted(args.out.iterdir()):
        print(f"{path.stat().st_size / 1e6:6.2f} MB  {path.name}")


if __name__ == "__main__":
    main()
