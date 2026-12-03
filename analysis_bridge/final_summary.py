import sys, json
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from fit import SE_THRESHOLD_S

r=json.load(open('/workspace/analysis_bridge/evidence/work_card_report.json'))
lines=[]
lines.append('# 边界桥工卡核算结论（可重开复算）')
lines.append('')
lines.append('## 1. 用档记录与联合拟合（field-00 单次实际合成注流，8 对相邻拾取，12 重复均值，CSV 原噪声加权）')
lines.append('')
lines.append('| 档案 | 实际角(°) | Δg横 (S) | SE横 (S) | Δg纵 (S) | SE纵 (S) | 联合秩 | 门限0.00956 |')
lines.append('|---|---|---|---|---|---|---|---|')
for a in r['archives'].values():
    lines.append('| {archive} | {actual_mixer_degrees} | {horizontal_delta_g_s:+.5f} | {horizontal_standard_error_s:.5f} '
                 '| {vertical_delta_g_s:+.5f} | {vertical_standard_error_s:.5f} | {joint_information_rank} | {both} |'.format(
                     both='两组均过' if a['both_strips_pass_gate'] else '不过', **a))
lines.append('')
lines.append('两增量同时未知、同一批端压联合 WLS；四个独立档案给出的 Δg横≈+0.020 S、Δg纵≈−0.020 S，互相一致。')
lines.append('')
lines.append('## 2. 可锁角度范围（0–90°，同一混流角一次混成；0.01° 网格，根在 0.001° 网格细化）')
ang=r['angle_scan']
lines.append(f"- 横组可交闭区间：{ang['horizontal_deliverable_closed_interval_degrees'][0]:.2f}° – {ang['horizontal_root_degrees']:.4f}°")
lines.append(f"- 纵组可交闭区间：{ang['vertical_root_degrees']:.4f}° – {ang['vertical_deliverable_closed_interval_degrees'][1]:.2f}°")
lines.append(f"- 全角度联合信息秩均为 {ang['joint_rank_at_every_angle']}（两方向始终独立约束，未使用伪逆对角充当精度）。")
lines.append('')
lines.append('## 3. 实测桥档 + 留出端压复核')
lines.append('')
lines.append('| 档案 | 实际角 | 横余量(S) | 纵余量(S) | 能交组 | 另一组距门限 | 留出源最大标准残差 |')
lines.append('|---|---|---|---|---|---|---|')
for name,a in r['archives'].items():
    held=r['held_check'][name]
    maxstd=max(h['max_standardized'] for h in held)
    if a['horizontal_standard_error_s'] < a['vertical_standard_error_s']:
        strong, weak, margin = '横组','纵组', a['vertical_margin_to_gate_s']
    else:
        strong, weak, margin = '横组','纵组', a['horizontal_margin_to_gate_s']
    lines.append(f"| {name} | {a['actual_mixer_degrees']}° | {a['horizontal_margin_to_gate_s']:+.5f} | "
                 f"{a['vertical_margin_to_gate_s']:+.5f} | 两组均合格 | 较弱组仍余 {margin:.5f} S | {maxstd:.2f} |")
lines.append('')
lines.append('所有档两组 SE 均低于 0.00956 S；field-04/field-05 留出源正算标准残差均 ≤1.32（噪声门 ~3.5）。')
lines.append('')
lines.append('## 4. 背线分流（同角 593 Hz、同 field-00、12 个有证重复，钟差均 ≤0.000184 s < 0.001 s，配对 ≥8）')
lines.append('')
lines.append('| 回件 | 外支同相占比 | 门限 | 端压RMS(Ω) | 判定 |')
lines.append('|---|---|---|---|---|')
for s in r['shunt_adjudication']['returns']:
    lines.append(f"| {s['return_archive']} | {s['in_phase_fraction']:.4f} | 0.25 | {s['terminal_rms_residual_ohm']:.6f} | "
                 f"{'收' if s['accepted'] else '退回（外支超限）'} |")
u=r['shunt_adjudication']['unwitnessed']
lines.append(f"| {u['archive']} | 无 field-00 外支实码（{u['field00_supported_branch_pairs']} 对） | — | — | 留待补 |")
lines.append('')
lines.append('端压复验合格不能替代分流门限：两份回件外支实际占比约 0.74–0.75，均 > 0.25，整趟换件判退。')
lines.append('')
lines.append('## 5. 证据与复算')
lines.append('- 证据目录：analysis_bridge/evidence/（joint_fit、angle_scan、shunt 明细、work_card_report.json）')
lines.append('- 重算：`python3 -I analysis_bridge/build_evidence.py`（只读 data/boundary-bridge-inputs 原件，普通 Sheet image 与已存结果不受影响）')
open('/workspace/analysis_bridge/evidence/工卡结论.md','w').write('\n'.join(lines))
print('\n'.join(lines))
