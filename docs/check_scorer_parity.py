"""
Check that docs/scorer.js gives the same default probabilities as the Python
model for every application in the dataset. Needs Node.js.

    python docs/check_scorer_parity.py
"""

import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import engineer  # noqa: E402

df = pd.read_csv(ROOT / "data" / "loan_applications.csv")
with open(ROOT / "src" / "artifacts" / "model.pkl", "rb") as f:
    model = pickle.load(f)
py_probs = model.predict_proba(engineer(df))[:, 1]

cols = ["annual_income_gbp", "loan_amount_gbp", "loan_to_value", "credit_score", "debt_to_income",
        "employment_years", "num_credit_lines", "delinquencies_2y", "has_mortgage",
        "collateral_coverage", "years_in_business", "loan_purpose", "business_sector"]
rows = df[cols].to_dict(orient="records")

js = """
const fs = require('fs');
globalThis.window = globalThis;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const { scoreApplication } = require(process.argv[3]);
const rows = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));
console.log(JSON.stringify(rows.map(r => scoreApplication(r, window.DASHBOARD_DATA.scorer))));
"""
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "run.js").write_text(js)
    (Path(tmp) / "rows.json").write_text(json.dumps(rows))
    out = subprocess.run(["node", str(Path(tmp) / "run.js"), str(ROOT / "docs" / "dashboard_data.js"),
                          str(ROOT / "docs" / "scorer.js"), str(Path(tmp) / "rows.json")],
                         capture_output=True, text=True, check=True).stdout
js_probs = json.loads(out)

diff = max(abs(a - b) for a, b in zip(py_probs, js_probs))
print(f"{len(rows)} applications, largest difference {diff:.2e}")
sys.exit(0 if diff < 1e-6 else 1)
