"""Freeze geometry-source digests and regenerate the final experiment matrix."""
from pathlib import Path
import datetime,hashlib,json,platform,subprocess
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sources():
    files=sorted(list((ROOT/'src').rglob('*.rs'))+list((ROOT/'examples').rglob('*.rs'))+[ROOT/'Cargo.toml',ROOT/'Cargo.lock'])
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
def main():
    import tomllib
    if tomllib.loads((ROOT/'Cargo.toml').read_text())['package']['version']!='0.2.0':
        raise RuntimeError('This runner freezes version 0.2.0. Extract output/catalan_hex_research_v0.2.0.zip (historical archive, not included in this repository) to reproduce it; current-version verification lives separately.')
    before=sources();commands=[]
    for example,extra,feature,log in [
        ('hex_research_experiment',[],True,'run.log'),
        ('hex_research_experiment',['intrinsic'],False,'run-intrinsic.log'),
        ('hex_research_experiment',['holdout'],False,'run-holdout.log'),
        ('hex_defect_experiment',['4','experiments/hex-finalization/legacy-lineage-defects.json','legacy'],False,'legacy-lineage.log'),
        ('hex_defect_experiment',['4','experiments/hex-finalization/balanced-lineage-defects.json','balanced'],True,'balanced-lineage.log'),
        ('hex_defect_experiment',['4','experiments/hex-finalization/intrinsic-lineage-defects.json','intrinsic'],False,'intrinsic-lineage.log'),
        ('hex_research_benchmark',[],False,'benchmark.log'),
    ]:
        command=['cargo','run','--locked','--release']
        if feature:command+=['--features','experimental-pentagon-calibration']
        command+=['--example',example,'--']
        if example=='hex_research_experiment':command+=['experiments/hex-finalization']
        command+=extra
        print('Running',example,extra,flush=True)
        with (HERE/log).open('w') as output:subprocess.run(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
        commands.append(command)
    assert sources()==before,'Geometry source changed during the freeze'
    provenance={'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'measurement_source_sha256':before,'commands':commands,'rustc':subprocess.check_output(['rustc','--version'],text=True).strip(),'platform':platform.platform(),'python':platform.python_version(),'package_version':'0.2.0','scope':'exploratory deterministic geometry; source unchanged throughout measurement'}
    (HERE/'measurement_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for script in ['validate_independent.py','analyze.py','make_figures.py']:
        print('Running',script,flush=True);subprocess.run(['python',str(HERE/script)],cwd=ROOT,check=True)
    print('Frozen experiment matrix and source digests verified.',flush=True)
if __name__=='__main__':main()
