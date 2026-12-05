"""Summarize independent precision diagnostics without changing frozen gates."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
folder=HERE/'diagnostics'
rows=[]
for path in sorted(folder.glob('*.json')):
    d=json.loads(path.read_text())
    if not isinstance(d,dict) or 'cases' not in d:continue
    derivatives=[g for case in d['cases'] for g in case['derivatives']]
    numpy_checks=[case[k] for case in d['cases'] for k in ('numpy_exact','numpy_polynomial') if k in case]
    rows.append(dict(case=d['case'],operator=d['op'],channels=d['channels'],engine=d['engine'],
        gpu_vs_fp64_max_absolute=max(g['gpu_vs_exact_fp64']['max_absolute'] for g in derivatives),
        gpu_vs_fp64_max_relative_l2=max(g['gpu_vs_exact_fp64']['l2_relative'] for g in derivatives),
        cpu_fp32_vs_fp64_max_absolute=max(g['original_cpu_fp32_vs_exact_fp64']['max_absolute'] for g in derivatives),
        cpu_fp32_vs_fp64_max_relative_l2=max(g['original_cpu_fp32_vs_exact_fp64']['l2_relative'] for g in derivatives),
        polynomial_vs_ideal_max_absolute=max(g['polynomial_vs_exact_fp64']['max_absolute'] for g in derivatives),
        polynomial_vs_ideal_max_relative_l2=max(g['polynomial_vs_exact_fp64']['l2_relative'] for g in derivatives),
        numpy_vs_fp64_max_absolute=max((g['max_absolute'] for g in numpy_checks),default=None),
        maximum_diagnostic_strict_violations=max(g['gpu_vs_original_cpu_fp32']['strict_rev2_violations'] for g in derivatives)))
runs=json.loads((folder/'runs.json').read_text())
record=dict(scope='Non-timed precision diagnostics on exactly the frozen arrays and upstreams; original14 frozen gates remain failures',
    fp64_reference='Values, learned weights, upstream and message normalizers promoted to binary64; same stored static coefficients',
    independent_check='Explicit NumPy analytic shared-neighbor-weight derivative agrees with FP64 Torch; exact-erf and pinned polynomial-erf equations checked separately',
    all_diagnostic_processes_passed=all(r['returncode']==0 for r in runs),rows=rows,
    interpretation='Observed errors are small in relative L2 and include FP32 reduction/rounding plus a distinct pinned-erf approximation contribution. This supports numerical rather than missing-term discrepancies for these fixtures; it does not pass or relax the frozen pointwise gate, or prove arbitrary-level equivalence.')
(HERE/'diagnostic-summary.json').write_text(json.dumps(record,indent=2)+'\n')
with (HERE/'diagnostic-summary.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps(record,indent=2))
