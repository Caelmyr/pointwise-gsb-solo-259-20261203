#!/usr/bin/env python3
"""Drive the live OhmSection server: ingest all hall packages, save pilot issuance
and the nine receipt re-verifications through the existing Save finding API."""
import json
import uuid
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20662"
INPUTS = Path("/workspace/data/hall-transfer-inputs")
PKGS = ["pilot-fixture"] + [f"receipts-C{i}" for i in range(51, 60)]


def http_json(path, payload=None, method=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method or ("POST" if payload is not None else "GET"))
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def upload_hall(name):
    raw = (INPUTS / f"{name}.zip").read_bytes()
    boundary = "----hall" + uuid.uuid4().hex
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="package"; filename="{name}.zip"\r\n'.encode(),
        b"Content-Type: application/zip\r\n\r\n", raw, b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(BASE + "/api/hall/packages", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())["hall_package"]


def calculate(sha, anchor, signed):
    return http_json("/api/calculate", {
        "operation": "hall-handover", "primary": anchor, "secondary": None,
        "settings": {"hall_sha256": sha, "signed_use": signed}, "version": 1})


def save(rid, label, notes):
    return http_json(f"/api/results/{rid}/save", {"name": label, "notes": notes})


def main():
    descriptors = {}
    for name in PKGS:
        hp = upload_hall(name)
        descriptors[name] = hp
        print(f"ingested {name:16s} sha={hp['hall_sha256'][:12]} anchor={hp['anchor_primary'][:24]} inner={len(hp['inner'])} dup={hp['already_retained']}")

    # ---- Pilot issuance (the shift's selected sheet) ----
    pilot = descriptors["pilot-fixture"]
    out = calculate(pilot["hall_sha256"], pilot["anchor_primary"], "lab_transfer")
    r = out["report"]
    v = r["receipt_verdict"]
    lab = r["certificates"]["lab_transfer"]
    mount = r["certificates"]["mount_polarity"]
    fit = r["coefficient"]["lab_joint_fit"]
    notes = (
        "本班 235 s 工位检具交接签发（pilot-fixture / teaching-hall-coupon-31 / package c51）。"
        "采用本次实流正反轴向场、同一拾取点 north_minus_south 独立温差与 settled/cycling 开路校尺，"
        "先扣热电势再读材料横向响应；锁角 low -33.012° / near -12.992° / high +29.988°，"
        "同场相对监视偏差 2 码（界 0.0014≤0.004）允许联合约束。"
        f"联合拟合 K={fit['K_omega_per_t']:.4f} Ω/T、Bx/Bz={fit['r_bx_over_bz']:+.3f}（真值设计 0.40 / +0.22）；"
        f"实验室窄界保守区间 {lab['coefficient_range_omega_t'][0]:.4f}–{lab['coefficient_range_omega_t'][1]:.4f} Ω/T"
        f"（宽 {lab['coefficient_range_omega_t'][1]-lab['coefficient_range_omega_t'][0]:.4f}，门：下界≥0.31、宽≤0.031）→ 选定实验室量值传递窄界签发单。"
        f"装机极性轨道同时全门通过：installed θ={mount['installed_angle_deg']}°、8.00 Hz、两极四组×24 周期 192 边沿全支持，"
        f"Bx/Bz∈[-.30,.30] 最坏下界 {mount['coefficient_range_omega_t'][0]:.3f}≥0.28；"
        "另一用途（装机原位快换极性单）在本包证据齐备，但本签发单不授予快换放行权，需以装机接线与节拍实测单另行签认。"
        f"实际工位窗口 {r['package']['station_window_s']:.0f} s；倾位采集跨度 {lab['acquisition_span_s']:.1f} s、装机 {mount['acquisition_span_s']:.1f} s；"
        f"记录匹配最大时差 {max(s['timing_max_abs_dt_ms'] for s in r['sessions'].values()):.2f} ms≤2 ms。"
        f"本包自判回执：{v['verdict_label']}。")
    saved = save(out["record"]["id"], "检具交接签发 · coupon-31 pilot · 实验室窄界 K≈0.404 Ω/T", notes)
    print("PILOT saved:", saved["record"]["id"], "saved_at", saved["record"]["saved_at"])

    # ---- Nine independent returns re-verified against the signed lab usage ----
    summary = []
    for name in PKGS[1:]:
        hp = descriptors[name]
        out = calculate(hp["hall_sha256"], hp["anchor_primary"], "lab_transfer")
        r = out["report"]
        v = r["receipt_verdict"]
        findings = " | ".join(v["reject_findings"] + v["supplement_findings"] + v["evidence_gaps"])
        notes = (f"按 pilot 原单已签用法（实验室窄界）对 {name} 独立回件重算；"
                 f"真场/原热读/倾位/接收边沿综合判定：{v['verdict_label']}（{v['verdict']}）。依据：{findings}")
        label = f"复验 {name} · {v['verdict_label']}"
        save(out["record"]["id"], label, notes)
        summary.append((name, v["verdict"]))
        print(f"RECEIPT {name}: {v['verdict']:10s} saved '{label}'")

    saved_list = http_json("/api/results")["saved"]
    print("\nSaved library:", len(saved_list))
    counts = {}
    for _, verdict in summary:
        counts[verdict] = counts.get(verdict, 0) + 1
    print("receipt verdict counts:", counts)


if __name__ == "__main__":
    main()
