"""SeaMem command line: verify, build and query. Without --execute no model is called."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import socket
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ['TIKTOKEN_CACHE_DIR'] = str(ROOT / 'token-cache')
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'engine/bridge'), str(ROOT/'engine/structure')]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):h.update(block)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError('Existing artifact differs: '+str(path))
        return
    with path.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())

def code_version():
    """Fingerprint of the code that builds requests; ties memories to the code that built them."""
    h=hashlib.sha256()
    files=sorted([*ROOT.glob('*.py'),*(ROOT/'engine').rglob('*.py'),*(ROOT/'engine').rglob('*.txt'),*(ROOT/'engine').rglob('*.json')])
    for path in files:
        if '__pycache__' in path.parts:continue
        h.update(path.relative_to(ROOT).as_posix().encode()+b'\0'+hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()

def offline_guard():
    def denied(*args,**kwargs):raise RuntimeError('Offline command: network disabled')
    socket.create_connection=socket.socket.connect=socket.socket.connect_ex=denied
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            mode,flags=args[1:3]
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (1|2|64|512|1024))
            if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(ROOT):
                raise PermissionError('Offline write outside bundle')
        elif event in ('subprocess.Popen','os.system'):
            raise PermissionError('Offline commands cannot launch external programs')
    sys.addaudithook(audit)

def load_functions(relative,names,namespace):
    path=ROOT/'engine/frozen'/relative
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError('Missing frozen function')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

def wire(semantic,cap=65536):
    """Execute original wire functions without importing historical runners."""
    from fusion.request_views import compact_evidence_views,host_policy_wire_view
    from fusion.wire_reference_view import compact_request
    import tiktoken
    scope=dict(json=json,compact_evidence_views=compact_evidence_views,host_policy_wire_view=host_policy_wire_view,
        FINAL_INSTRUCTION='Return only the required answer text, without an outer answer JSON envelope. Follow the question output requirements.')
    load_functions('wire_base.py.txt',['wire'],scope)
    original=scope['wire']
    scope=dict(json=json,tiktoken=tiktoken,compact_request=compact_request,ORIGINAL_WIRE=original)
    load_functions('wire_capped.py.txt',['wire'],scope)
    return scope['wire'](semantic,cap)

FINAL_INSTRUCTION='Return JSON with exactly one string field named answer. Follow the question output requirements.'

def attach(memory, context):
    import survey_token_budget as interface
    import survey as survey
    import retrieval_view as view
    import group_bootstrap as groups
    import catalog_delivery as delivery
    interface.attach(memory,enabled=True)
    survey.attach(memory,enabled=True,artifact=read(ROOT/context['structure']),
        descriptions=read(ROOT/context['descriptions']),fraction=.5,fixed=False)
    view.attach(memory,enabled=True)
    groups.attach(memory,enabled=True)
    delivery.attach(memory,enabled=True)
    return memory

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('verify','build','query'))
    parser.add_argument('--config',default='configs/gpt-5.4-mini.json')
    parser.add_argument('--memory',default='work/memory')
    parser.add_argument('--run',default='work/run-1')
    parser.add_argument('--execute',action='store_true',help='Call the configured models (paid); otherwise print a zero-call plan')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--pilot',action='store_true',help='Five questions per task, 70 in total, in the same resumable run')
    args=parser.parse_args()
    if args.command=='verify' or not args.execute:offline_guard()
    if args.command=='verify':
        from release_checks import verify
        verify();return 0
    from runner import build,query
    return {'build':build,'query':query}[args.command](args)

if __name__=='__main__':sys.exit(main())
