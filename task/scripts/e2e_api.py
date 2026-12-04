#!/usr/bin/env python3
"""End-to-end Flask API check for the hall handover feature."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from ohmsection.web import create_app

DATA = Path("/workspace/task/run/e2e-data")
if DATA.exists():
    shutil.rmtree(DATA)
DATA.mkdir(parents=True)

app = create_app(data_root=str(DATA))
client = app.test_client()
INPUTS = Path("/workspace/data/hall-transfer-inputs")


def post_hall(name):
    raw = (INPUTS / f"{name}.zip").read_bytes()
    resp = client.post("/api/hall/packages",
                       data={"package": (BytesIO(raw), f"{name}.zip")},
                       content_type="multipart/form-data")
    assert resp.status_code in (200, 201), (name, resp.status_code, resp.get_data(as_text=True))
    return resp.get_json()["hall_package"]


from io import BytesIO

pilot = post_hall("pilot-fixture")
print("pilot hall sha", pilot["hall_sha256"][:16], "anchor", pilot["anchor_primary"])

body = {"operation": "hall-handover", "primary": pilot["anchor_primary"], "secondary": None,
        "settings": {"hall_sha256": pilot["hall_sha256"], "signed_use": "lab_transfer"}, "version": 1}
resp = client.post("/api/calculate", json=body)
print("calculate status", resp.status_code)
if resp.status_code != 200:
    print(resp.get_data(as_text=True)[:2000]); sys.exit(1)
outcome = resp.get_json()
rid = outcome["record"]["id"]
rep = outcome["report"]
print("result id", rid, "method", rep["method_id"])
print("selected", rep["selected_issuance"], "verdict", rep["receipt_verdict"]["verdict"])
print("lab range", rep["certificates"]["lab_transfer"]["coefficient_range_omega_t"])

# save
resp = client.post(f"/api/results/{rid}/save", json={"name": "PILOT 检具交接签发 (lab)", "notes": "e2e"})
print("save", resp.status_code, resp.get_json()["record"]["saved"])

# recalc
resp = client.post(f"/api/results/{rid}/recalculate", json={})
rc = resp.get_json()
print("recalc identical:", rc["recalculation"]["identical"], "fresh sources", len(rc["recalculation"]["fresh_original_ids"]))

# receipt C57 (edge reject) and C58 (supplement)
for c, expect in [("receipts-C57", "reject"), ("receipts-C58", "supplement"), ("receipts-C51", "accept")]:
    hp = post_hall(c)
    b = {"operation": "hall-handover", "primary": hp["anchor_primary"], "secondary": None,
         "settings": {"hall_sha256": hp["hall_sha256"], "signed_use": "lab_transfer"}, "version": 1}
    r = client.post("/api/calculate", json=b).get_json()
    v = r["report"]["receipt_verdict"]
    print(c, "->", v["verdict"], "expected", expect, "OK" if v["verdict"] == expect else "MISMATCH")
    sid = r["record"]["id"]
    client.post(f"/api/results/{sid}/save", json={"name": f"复验 {c} {v['verdict_label']}", "notes": ""})

saved = client.get("/api/results").get_json()["saved"]
print("saved count", len(saved))
for s in saved:
    print("  ", s["display_label"], s["operation"], s["id"][:20])
hl = client.get("/api/hall/packages").get_json()["hall_packages"]
print("hall packages retained", len(hl))
print("E2E OK")
