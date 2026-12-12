"""Offline checks: construction on a synthetic source, structure overlay and scorer glue. No provider calls."""
from dataclasses import asdict
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from seamem import offline_guard
from runner import stage,ingest_memory

def main():
    import tiktoken;tiktoken.get_encoding('o200k_base')  # cached before the network is disabled
    offline_guard()
    from harness.kernels import BundledKernels,preload
    import structure_owners
    import scoring
    kernels=BundledKernels();preload(kernels)
    try:
        modules=stage();c=modules('contracts');runtime=modules('runtime')
        source=c.SourceEvidence('synthetic-validation',1,'Alice keeps a blue notebook.\nBob keeps a green notebook.')
        descriptor=dict(context_id='synthetic',payload=dict(sources=[asdict(source)]),config=asdict(runtime.FusionConfig()))
        captured=[]
        class Synthetic:
            def invoke(self,op,semantic):
                assert semantic['payload']['query_blind'] and semantic['stage']=='observe'
                captured.append(semantic)
                return dict(claims=[],complete_sources=[r['source'] for r in semantic['payload']['sources']])
        memory=ingest_memory(descriptor,Synthetic(),kernels)
        assert memory.snapshot.sources[0].raw_text==source.raw_text and len(captured)==1
        overlay=structure_owners.build(memory.snapshot,kernels,modules('owner'))
        assert overlay['configuration']['provider_calls']==0
        case=dict(benchmark='MemoryAgentBench',setting='icl_trec_coarse_6600shot_balance',stratum='icl_trec_coarse_6600shot_balance',
                  primary_metric='exact_match',metric_data=dict(reference_answers=['3']))
        assert scoring.offline_score(case,'label: 3')['exact_match']
        assert isinstance(scoring.parse_judge('fluency','{"fluency":1}'),dict)
    finally:kernels.close()
    print(json.dumps(dict(passed=True,provider_calls=0)),flush=True)

if __name__=='__main__':main()
