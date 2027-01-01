"""Run the notebook's own data cells and save the exact token IDs for the MLX run."""
import json
import sys
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "When2Call_Qwen3_8B.ipynb"
cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]}
exec(cells["step-03"].replace("RUN_DIR.mkdir()", ""))
exec(cells["step-04"])

eos = tokenizer.eos_token_id  # TRL appends EOS to both responses.
Path(sys.argv[1]).write_text(json.dumps({
    "train": [
        {"p": tokens(r["prompt"]), "c": tokens(r["chosen"]) + [eos], "r": tokens(r["rejected"]) + [eos]}
        for r in training_set
    ],
    "heldout": heldout,
    "meta": {
        "model_revision": model_revision, "data_revision": data_revision,
        "train_skips": train_skips, "eligible": test_eligible, "test_skips": test_skips,
    },
}))
