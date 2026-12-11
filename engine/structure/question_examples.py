"""O3: discourse-delimited demonstrations affect retrieval, never task semantics.

No dataset names, story names, target_scope gate or model calls. Ambiguous,
inline and unclosed examples remain active. This is a conservative structural
detector, not a claim to recognize arbitrary implicit demonstrations.
"""
from dataclasses import dataclass, replace
import inspect
import re
import textwrap
from types import MethodType

from structure_query import baseline

OPEN = re.compile(r'(?im)^[ \t]*(?:for\s+example|examples?|demonstrations?|illustrations?)\s*:\s*$')
RETURN = re.compile(r'(?im)^[ \t]*(?:now\s+(?:answer|summarize|respond|solve|classify|complete|write)\b|(?:actual|your|real)\s+(?:task|request|question)\s*:|here\s+is\s+the\s+(?:conversation|question|request|task)\s*:)')
PAIR = re.compile(r'(?im)^[ \t]*(?:output|answer|summary|response|the recommendations are)\s*:')
INPUT = re.compile(r'(?im)^[ \t]*(?:question|input|user|text)\s*:|^[ \t]*\[[^\n\]]+\]')


@dataclass(frozen=True)
class View:
    original: str
    spans: tuple

    @property
    def retrieval(self):
        out=[];start=0
        for a,b in self.spans:out.append(self.original[start:a]);start=b
        return ''.join(out)+self.original[start:]

    def marked(self):
        out=[];start=0
        for a,b in self.spans:
            out.extend((self.original[start:a],'<question_demonstration status="non_evidence_for_target" instructional_role="preserved">\n',self.original[a:b],'\n</question_demonstration>\n'))
            start=b
        return ''.join(out)+self.original[start:]


def detect(question):
    spans=[];last=0
    for opening in OPEN.finditer(question):
        if opening.start()<last:continue
        closing=RETURN.search(question,opening.end())
        if closing is None:continue
        body=question[opening.end():closing.start()]
        if not PAIR.search(body) or not INPUT.search(body):continue
        # Only a complete demonstration preceding an explicit return to the
        # real request is separated. Original bytes remain in both model views.
        if not question[closing.end():].strip():continue
        spans.append((opening.start(),closing.start()));last=closing.start()
    return View(question,tuple(spans))


class ModelView:
    def __init__(self,base,view):self.base,self.view=base,view
    def __getattr__(self,name):return getattr(self.base,name)
    def complete(self,request):
        if request.stage in ('plan','answer'):
            assert request.payload['question'] in (self.view.retrieval,self.view.original)
            request=replace(request,payload=dict(request.payload,question=self.view.marked()))
        return self.base.complete(request)


def query(memory,question):
    view=detect(question)
    if not view.spans:return memory._o3_original_query(question)
    original=memory.backend
    memory._semantic_receipt(dict(event='example_retrieval_view',spans=view.spans,
        original_characters=len(question),example_characters=sum(b-a for a,b in view.spans),
        retrieval_query=view.retrieval,model_examples_preserved=True))
    memory.backend=ModelView(original,view)
    try:
        packet=memory._o3_original_query(view.retrieval)
        return replace(packet,question_sha256=memory._semantic_native.text_hash(question))
    except BaseException:
        memory.backend=original
        raise


def attach(memory,*,enabled=False):
    if not enabled:return memory
    memory._o3_original_query=memory.query
    memory.query=MethodType(query,memory)
    return memory
