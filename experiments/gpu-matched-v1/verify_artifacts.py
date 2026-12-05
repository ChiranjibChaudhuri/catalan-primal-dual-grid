"""Verify retained result provenance and sample counts against frozen sources."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
cache={}
def sha(path):
    if path not in cache:cache[path]=hashlib.sha256(path.read_bytes()).hexdigest()
    return cache[path]

errors=[];results=list((HERE/'results').glob('*.json'));passed=0;failed=0;scopes=0
for path in results:
    record=json.loads(path.read_text())
    for relative,want in record['environment']['source_sha256'].items():
        frozen=HERE/'source-v2'/relative
        if not frozen.exists() or sha(frozen)!=want:errors.append(f'{path.name}: frozen source mismatch {relative}')
    fixture=HERE/'cases'/record['case']/f"{record['op']}-c{record['channels']}.npz"
    if sha(fixture)!=record['fixture_sha256']:errors.append(f'{path.name}: fixture hash mismatch')
    if record['passed']:
        passed+=1
        for name,timing in record['timings'].items():
            scopes+=1
            if timing['warmup']!=5 or len(timing['samples_ms'])!=20:errors.append(f'{path.name}: incorrect warmup/host samples {name}')
            if len(timing['cuda_event']['samples_ms'])!=20:errors.append(f'{path.name}: incorrect event samples {name}')
            if any(value<0 for value in timing['samples_ms']+timing['cuda_event']['samples_ms']):errors.append(f'{path.name}: negative time {name}')
    else:
        failed+=1
        if record.get('timings'):errors.append(f'{path.name}: failed gate has timings')
expected=4*len(list((HERE/'cases').glob('*/*-c*.npz')))
if len(results)!=expected:errors.append(f'Expected {expected} result records, found {len(results)}')
record=dict(artifact_provenance_valid=not errors,expected_records=expected,retained_records=len(results),
    correctness_gate_passed_records=passed,correctness_gate_failed_records=failed,
    sampled_execution_scopes=scopes,host_samples_per_scope=20,cuda_event_samples_per_scope=20,
    frozen_source_files=8,fixture_and_source_hashes_checked=len(cache),errors=errors,
    note='Provenance/sample verification does not turn numerical gate failures into passes. Excluded preliminary/contended/failed-diagnostic records remain separately retained.')
(HERE/'artifact-verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
raise SystemExit(0 if not errors else 1)
