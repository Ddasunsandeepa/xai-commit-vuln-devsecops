"""Environment inventory without installs or model loading."""
import sys
import os
import json
import subprocess
from importlib import metadata
PACKAGES=("torch","transformers","safetensors","tokenizers","numpy","huggingface-hub")

def environment_report(probe_torch=False):
    versions={}
    for name in PACKAGES:
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:versions[name]=None
    proposed={"torch":"2.14.1","transformers":"5.16.1","safetensors":"0.8.0","tokenizers":"0.23.1","numpy":"2.2.6"}
    mismatches=[name for name,version in proposed.items() if (versions[name] or "").split("+")[0]!=version]
    report={"proposed_pin_mismatches":mismatches,"complete_dependency_lock_verified":False,"schema_version":"1","python":sys.version.split()[0],"packages":versions,"packages_present":all(versions.values()),"runtime_compatibility":"unverified","model_load_tested":False,"cuda_probe":"not_requested","installs_performed":False}
    if probe_torch:
        # A bounded child process keeps optional native imports outside the verifier.
        code="import torch,json; print(json.dumps({'torch':torch.__version__,'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'device_count':torch.cuda.device_count()}))"
        try:
            child=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True,timeout=30,env=os.environ|{"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
            report["cuda_probe"]=json.loads(child.stdout) if child.returncode==0 else "native_runtime_unavailable"
        except (subprocess.TimeoutExpired,json.JSONDecodeError):report["cuda_probe"]="probe_failed"
    return report
