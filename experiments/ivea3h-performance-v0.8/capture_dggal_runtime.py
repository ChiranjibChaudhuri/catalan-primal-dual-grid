import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
import dggal

root=Path(dggal.__file__).parent
files=[root/"dggal.py",root/"__init__.py"]+list((root/"bin").glob("*.dll"))+list(root.parent.glob("_pydggal*.pyd"))
record=dict(version=importlib.metadata.version("dggal"),executable=sys.executable,
            package_path=str(root),files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(Path(__file__).parent/"raw/dggal-runtime-provenance.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
