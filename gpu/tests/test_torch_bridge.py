"""The consumer owns a dedicated tinygrad runtime in a fresh process."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import pytest


def test_isolated_consumer_torch_bridge_outputs_dtypes_and_all_vjps():
    if importlib.util.find_spec('torch') is None or importlib.util.find_spec('tinygrad') is None:
        pytest.skip('optional Torch/tinygrad integration environment required')
    checks=Path(__file__).with_name('torch_bridge_checks.py')
    result=subprocess.run([sys.executable,'-m','pytest',str(checks),'-q'],capture_output=True,text=True,timeout=240)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert '7 passed' in result.stdout,result.stdout
