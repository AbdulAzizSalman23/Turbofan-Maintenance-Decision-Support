import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cmapss.data import audit, load_subset  # noqa: E402

raw = Path(__file__).resolve().parents[1] / "data" / "raw"
train, test, rul = load_subset(raw, "FD001")
print(train.head(3).to_string())
print(json.dumps(audit(train, test, rul), indent=2))