"""Read how a model was trained, so scoring always uses the same input."""

import json
from pathlib import Path


def input_settings(model: str, split: str | None) -> tuple[str, int]:
    """Product fields and max length used in training. Hub models get the title defaults.

    Pass split=None when no quality is measured.
    """
    report = Path(model).parent / "report.json"
    if not Path(model).exists():
        return "title", 128
    args = json.loads(report.read_text(encoding="utf-8"))["args"]
    if "n_dev_queries" in args and split == "dev":
        raise SystemExit("train_cross_encoder.py holds out other queries, so this model has "
                         "trained on most of the shared dev set. Score it on test only.")
    return args.get("fields", "title"), args["max_length"]
