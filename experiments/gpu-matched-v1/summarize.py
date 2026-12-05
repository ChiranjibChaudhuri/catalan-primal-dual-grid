"""Summarize retained raw paired sessions without dropping failed cases."""
import csv
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
records=[json.loads(p.read_text()) for p in sorted((HERE/'results').glob('*.json'))]
bykey={}
failures=[]
for record in records:
    key=(record['case'],record['op'],record['channels'],record['session'])
    bykey.setdefault(key,{})[record['engine']]=record
    if not record.get('passed'):failures.append(dict(case=key[0],op=key[1],channels=key[2],session=key[3],engine=record['engine'],failure=record.get('failure')))
    for operation,capture in record.get('capture',{}).items():
        if not capture.get('passed'):failures.append(dict(case=key[0],op=key[1],channels=key[2],session=key[3],engine=record['engine'],operation=operation,failure=capture.get('failure')))
rows=[]
for key,engines in bykey.items():
    tg,tr=engines.get('tinygrad',{}),engines.get('torch',{})
    if not tg.get('passed') or not tr.get('passed'):continue
    for scope in ('forward','vjp','update'):
        t=tg.get('timings',{}).get(scope+'_tinyjit')
        g=tr.get('timings',{}).get(scope+'_cuda_graph')
        e=tr.get('timings',{}).get(scope+'_eager')
        if t is None or e is None:continue
        rows.append(dict(case=key[0],operator=key[1],channels=key[2],session=key[3],scope=scope,
            tinygrad_tinyjit_ms=t['median_ms'],torch_cuda_graph_ms=None if g is None else g['median_ms'],
            torch_eager_ms=e['median_ms'],torch_graph_over_tinygrad=None if g is None else g['median_ms']/t['median_ms'],
            torch_eager_over_tinygrad=e['median_ms']/t['median_ms'],
            tinygrad_cuda_event_ms=t.get('cuda_event',{}).get('median_ms'),
            torch_graph_cuda_event_ms=None if g is None else g.get('cuda_event',{}).get('median_ms'),
            torch_eager_cuda_event_ms=e.get('cuda_event',{}).get('median_ms')))
expected_records=4*sum(1 for p in (HERE/'cases').glob('*/*-c*.npz'))
summary=dict(scope='Matched sparse operators, exact default snapshot, no whole-model/geospatial accuracy claim',
    rows=rows,failed_records=failures,raw_records=len(records),passed_records=sum(bool(r.get('passed')) for r in records),
    expected_records=expected_records,complete=len(records)==expected_records,all_checks_and_capture_modes_passed=not failures,
    note='Ratios greater than one favor tinygrad. CUDA graph and eager modes are separate. Memory metrics remain framework specific.')
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if rows:
    with (HERE/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps(dict(records=len(records),passed=summary['passed_records'],paired_rows=len(rows),failures=len(failures)),indent=2))
