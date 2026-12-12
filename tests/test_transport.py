"""Network-disabled lifecycle tests with synthetic provider responses."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from seamem import ROOT,read,save,offline_guard
from transport import Calls,Stopped,configured_request

class Clock:
    def __init__(self):self.time=1000.
    def now(self):return self.time
    def sleep(self,n):self.time+=n

def response(content='ok',usage=True):
    value=dict(choices=[dict(message=dict(content=content),finish_reason='stop')])
    if usage:value['usage']=dict(prompt_tokens=10,completion_tokens=5,total_tokens=15)
    return json.dumps(value).encode()

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.clock=Clock();self.root='work/transport-tests/'+uuid.uuid4().hex
        self.cfg=read(ROOT/'configs/gpt-5-mini.json');self.cfg['accounting_db']=self.root+'/accounting.sqlite'
        self.cfg['retry'].update(retry_seconds=.1,probe_seconds=.2)
        self.profile=self.cfg['internal'];self.profile['limits']=dict(tpm=1000000,rpm=10000,inflight=2)
        self.profile['prices_per_million']=dict(input=1.0,output=1.0)
        self.req=dict(model='gpt-5-mini',messages=[dict(role='user',content='Synthetic lifecycle fixture')],max_completion_tokens=20)
    def calls(self,sender):return Calls(self.cfg,self.root,sender=sender,sleep=self.clock.sleep,clock=self.clock.now)
    def test_retry_identical_then_resume_without_call(self):
        received=[]
        def sender(req,profile):
            received.append(deepcopy(req))
            return (429,{'retry-after':'1'},b'{"error":"fixture"}') if len(received)==1 else (200,{},response())
        calls=self.calls(sender)
        self.assertEqual(calls.call('question',self.req,self.profile),'ok')
        self.assertEqual(received,[self.req,self.req])
        calls=self.calls(lambda *a: self.fail('Successful request resent'))
        self.assertEqual(calls.call('question',self.req,self.profile),'ok')
        self.assertEqual(calls.summary()['physical_calls'],2)
        self.assertTrue(any(r['status']=='unknown' for r in calls.summary()['states']))
    def test_recover_raw_response_before_settlement(self):
        calls=self.calls(lambda *a:self.fail('Unexpected dispatch'))
        logical=self.root+'/question';folder=ROOT/self.root/'calls/crash/attempt-0000'
        calls.reserve(logical,self.req,self.profile,folder,0)
        (folder/'response.raw').write_bytes(response())
        recovered=self.calls(lambda *a:self.fail('Durable response resent'))
        self.assertEqual(recovered.call('question',self.req,self.profile),'ok')
        self.assertEqual(recovered.summary()['physical_calls'],1)
    def test_interrupted_dispatch_retains_reservation(self):
        calls=self.calls(lambda *a:None)
        folder=ROOT/self.root/'calls/interrupted/attempt-0000'
        calls.reserve(self.root+'/question',self.req,self.profile,folder,0)
        recovered=self.calls(lambda *a:(200,{},response()))
        self.assertEqual(recovered.call('question',self.req,self.profile),'ok')
        self.assertEqual(recovered.summary()['physical_calls'],2)
        self.assertTrue(any(s['status']=='unknown' and s['usd']>0 for s in recovered.summary()['states']))
    def test_changed_request_refuses_resume(self):
        calls=self.calls(lambda *a:(200,{},response()))
        calls.call('question',self.req,self.profile)
        with self.assertRaises(Stopped):calls.call('question',dict(self.req,model='different'),self.profile)
    def test_unknown_usage_is_not_zero(self):
        calls=self.calls(lambda *a:(200,{},response(usage=False)))
        calls.call('question',self.req,self.profile)
        self.assertGreater(calls.summary()['conservative_usd'],0)
        receipt=next((ROOT/self.root/'calls').glob('*/attempt-0000/receipt.json'))
        self.assertTrue(read(receipt)['usage_unknown']);self.assertIsNone(read(receipt)['usage'])
    def test_budget_blocks_before_dispatch(self):
        self.cfg['budget_usd']=0.000000001
        calls=self.calls(lambda *a:self.fail('Budget-blocked request dispatched'))
        with self.assertRaises(Stopped):calls.call('question',self.req,self.profile)
        self.assertEqual(calls.summary()['physical_calls'],0)
    def test_authentication_failure_is_not_retried(self):
        received=[]
        def sender(*args):received.append(1);return 401,{},b'{"error":"fixture"}'
        calls=self.calls(sender)
        with self.assertRaises(Stopped):calls.call('question',self.req,self.profile)
        self.assertEqual(len(received),1)
        self.assertTrue(calls.stopped.is_set())
    def test_malformed_response_is_not_retried(self):
        calls=self.calls(lambda *a:(200,{},b'{}'))
        with self.assertRaises(Stopped):calls.call('question',self.req,self.profile)
        self.assertTrue(calls.stopped.is_set())
    def test_model_projection_preserves_frozen_content(self):
        original=dict(model='gpt-5.4-mini',reasoning_effort='medium',response_format=dict(type='json_object'),max_completion_tokens=65536,
            messages=[dict(role='system',content='Return one JSON object.'),dict(role='user',content='{"stage":"plan"}')])
        for name in ('gpt-5.4-mini','gpt-5-mini','deepseek-flash'):
            cfg=read(ROOT/'configs'/f'{name}.json')
            value=configured_request(original,cfg['internal'])
            self.assertEqual(original['messages'],value['messages'])
            self.assertEqual(original['response_format'],value['response_format'])
            self.assertEqual(original['max_completion_tokens'],value.get('max_completion_tokens',value.get('max_tokens')))
            changed={k for k in original.keys()|value.keys() if original.get(k)!=value.get(k)}
            self.assertLessEqual(changed,{'model','reasoning_effort','max_completion_tokens','max_tokens','thinking'})

if __name__=='__main__':
    import tiktoken;tiktoken.get_encoding('o200k_base')  # cached before the network is disabled
    offline_guard()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TransportTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
