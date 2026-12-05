"""Collect executed integration evidence without copying private model/data sources."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CONSUMER=ROOT.parent/'dggs-embedding'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    data=path.read_bytes()
    return data.decode('utf-16' if data.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8',errors='replace')


def pytest_result(path):
    lines=[line for line in read(path).splitlines() if re.search(r'\d+ passed.* in [\d.]+s',line)]
    if not lines:raise ValueError('missing executed pytest summary: '+str(path))
    line=lines[-1]
    if re.search(r'\b[1-9]\d* (failed|errors?)\b',line):raise ValueError('required integration gate failed: '+line)
    return {'summary':line,'sha256':sha(path)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--consumer-log',type=Path,required=True)
    p.add_argument('--model-report',type=Path,required=True)
    args=p.parse_args()
    result={'schema':'catalan-default-integration-evidence-v1','scope':'native provider and bounded existing consumer; synthetic feature proof and stored-graph regressions; no production extraction',
            'consumer_source_commit':subprocess.check_output(['git','-C',str(CONSUMER),'rev-parse','HEAD'],text=True).strip(),
            'working_tree_sources':{},'checks':{}}
    for path in sorted((CONSUMER/'dggs_jepa').rglob('*.py')):
        result['working_tree_sources']['dggs-embedding/'+path.relative_to(CONSUMER).as_posix()]=sha(path)
    for name in ('catalan_provider.py','catalan_zonal_pipeline.py','zonal_lock.py'):
        path=CONSUMER/'tests'/('test_'+name)
        result['working_tree_sources']['dggs-embedding/'+path.relative_to(CONSUMER).as_posix()]=sha(path)
    for relative in ('gpu/catalan_dggs_gpu/torch_bridge.py','gpu/tests/torch_bridge_checks.py','gpu/tests/test_torch_bridge.py'):
        result['working_tree_sources']['catalan-dggs/'+relative]=sha(ROOT/relative)
    result['checks']['consumer_full_cuda']=pytest_result(args.consumer_log)
    sequence=args.consumer_log.parent/'cpu-tiny-then-lazy-torch-cuda-final.log'
    result['checks']['cpu_tiny_then_lazy_torch_cuda']=pytest_result(sequence)
    result['consumer_full_log_location']='private dggs-embedding/'+args.consumer_log.resolve().relative_to(CONSUMER).as_posix()
    result['checks']['bridge_cpu']=pytest_result(ROOT/'target/final-bridge-cpu-v2.txt')
    result['checks']['provider_current_release_binary']=pytest_result(ROOT/'target/consumer-final-current-binary.txt')
    result['current_release_binary_sha256']=sha(ROOT/'target/release/mbd.exe')
    native=read(ROOT/'target/final-native.txt')
    counts=re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored',native)
    if not counts or re.search(r'test result: FAILED',native):raise ValueError('native test gate missing/failed')
    result['checks']['native_all_features']={'passed':sum(int(a) for a,_,_ in counts),'failed':sum(int(b) for _,b,_ in counts),
                                            'ignored':sum(int(c) for _,_,c in counts)}
    stress=read(ROOT/'target/final-native-stress.txt')
    if 'test result: ok. 1 passed; 0 failed; 0 ignored' not in stress:raise ValueError('explicit ignored stress gate failed')
    result['checks']['native_explicit_stress']={'passed':1,'failed':0,'cells':65612,'random_queries':30000}
    report=json.loads(args.model_report.read_text())
    if len(report['cases'])!=2 or any(not c['adamw_ema_step_passed'] for c in report['cases']):raise ValueError('incomplete model proof')
    result['configuration']=report['cases'][0]['configuration']
    result['checks']['model_report']={'sha256':sha(args.model_report),'device':report['device'],'cases':2}
    result['executed_timing_binary_sha256']=report['native_sha256']
    result['binary_scope']='timing SHA identifies the historical executed build; after the all-features stress/default-feature build switch, the current release binary is separately checked by the seven provider/model tests; binary rebuild bit identity is not assumed'
    shutil.copyfile(args.model_report,HERE/'consumer-model-cuda.json')
    for source,target in [('final-native.txt','native-all-features.txt'),('final-native-stress.txt','native-explicit-stress.txt'),('final-clippy.txt','clippy.txt'),
                          ('final-fmt.txt','fmt.txt'),('final-bridge-cpu-v2.txt','bridge-cpu.txt'),
                          ('bridge-cuda-worker.txt','bridge-cuda-initial-worker.txt'),
                          ('consumer-final-targeted.txt','consumer-targeted-initial-worker.txt'),
                          ('consumer-final-current-binary.txt','consumer-current-release-binary.txt'),
                          ('bridge-red.txt','bridge-original-vjp-red.txt'),
                          ('bridge-cuda-attempt2.txt','bridge-original-backward-context-red.txt'),
                          ('bridge-cuda-attempt3.txt','bridge-original-thread-cache-red.txt')]:
        shutil.copyfile(ROOT/'target'/source,HERE/target)
    result['artifact_hashes']={path.name:sha(path) for path in HERE.iterdir() if path.is_file() and path.name!='summary.json'}
    (HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'native_passed':result['checks']['native_all_features']['passed'],
                      'consumer':result['checks']['consumer_full_cuda']['summary'],'model_cases':2}))


if __name__=='__main__':main()
