"""Qualify candidate semantic metadata; recover the pilot profiles without replaying media."""
import hashlib
import json
import tempfile
import sys
import time
from pathlib import Path
from process import CONTROL, ROOT, OUT, put
import adapter
from release.staged import manifest

def qualify(receipt):
    data=json.loads(receipt.read_bytes())
    unit=data["unit"]
    stage=ROOT/"staging-v1"/unit
    dest=OUT/"standard_v3"/unit
    src=Path(data["source"])
    profile=stage/"profile.json"
    expected=adapter.profile(src)
    info_path=dest/"meta/info.json"
    success_path=dest/"SUCCESS.json"
    info=json.loads(info_path.read_bytes())
    success=json.loads(success_path.read_bytes())
    custom=info["custom"]
    profile_before=json.loads(profile.read_bytes())
    # New units already contain the expected profile. For pilot units prove that
    # rebuilding the old manifest gives the old hash before updating its semantics.
    if profile_before!=expected or success["manifest_sha256"]!=custom["manifest_sha256"] or custom['action']!=expected['action']:
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            def fingerprint(prof):
                p=folder/"profile.json";p.write_text(json.dumps(prof))
                return hashlib.sha256(manifest(stage,p,folder).read_bytes()).hexdigest()
            new=fingerprint(expected)
            old=fingerprint(profile_before)
            if {success["manifest_sha256"], custom["manifest_sha256"]}-{new,old}:
                raise ValueError("unexpected pre-existing manifest hash")
            custom['action']=expected['action']
            custom['source'].update(expected['source'])
            custom['manifest_sha256']=new
            success['manifest_sha256']=new
            put(info_path,info);put(success_path,success);put(profile,expected)
    assert custom['action']==expected['action'] and all(custom['source'][k]==v for k,v in expected['source'].items())
    put(CONTROL/'qualified'/(unit+'.json'),dict(unit=unit,manifest_sha256=success['manifest_sha256'],
        raw_revision=adapter.REV,pipeline=success["pipeline_revision"],arm_layout=expected['source']['arm_layout'],
        adapter_sha256=hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest()))
if __name__=='__main__':
    while True:
        pending=[p for p in (CONTROL/'passed').glob('*.json') if not (CONTROL/'qualified'/p.name).exists()]
        for receipt in pending:qualify(receipt)
        if (CONTROL/'progress.json').exists() and json.loads((CONTROL/'progress.json').read_bytes())['complete'] and not pending:break
        if "--once" in sys.argv:break
        time.sleep(15)
