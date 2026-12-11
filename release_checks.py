"""Environment check; no network, credentials or model calls."""
import importlib.metadata
import json
import platform
import re
from seamem import ROOT,read

def verify():
    """Report installed versions that differ from requirements.txt and check the question list."""
    differing={}
    for line in (ROOT/'requirements.txt').read_text(encoding='utf-8').splitlines():
        match=re.match(r'([A-Za-z0-9_.-]+)==(\S+)',line.strip())
        if not match:continue
        name,expected=match.groups()
        try:actual=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:actual=None
        if actual!=expected:differing[name]=dict(expected=expected,installed=actual)
    membership=read(ROOT/'data/membership.json')
    if len(membership['jobs'])!=2071 or len(membership['contexts'])!=124:raise ValueError('Question list changed')
    prepared=sum((ROOT/j['case']).exists() for j in membership['jobs'])
    print(json.dumps(dict(python=platform.python_version(),platform=platform.system(),dependency_differences=differing,
        questions=2071,histories=124,prepared_questions=prepared,provider_calls=0),indent=2),flush=True)
