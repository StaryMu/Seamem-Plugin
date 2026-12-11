"""Generic retrieval projection; full instructions remain in model views."""
from dataclasses import dataclass, replace
import re
from types import MethodType

from question_examples import detect as demonstrations

TARGET=re.compile(r'(?im)^\s*(?:(?:now\s+)?answer\s+the\s+question|(?:actual|your|real)\s+(?:question|input|request)|question|input|text)\s*:\s*')
CONVERSATION=re.compile(r'(?im)^\s*here\s+is\s+the\s+conversation\s*:\s*')
OUTPUT=re.compile(r'(?im)\s*\n\s*(?:answer|output|response|label|the recommendations are)\s*:\s*$')
CONTEXT=re.compile(r'(?i)^\s*based\s+on\s+(?:the\s+)?(?:provided\s+)?(?:knowledge\s+pool|context|documents|chat\s+history)\s*,\s*')
DATE=re.compile(r'(?im)^\s*current\s+date\s*:[^\n]+')
EMPTY_SCOPE=re.compile(r'(?is)^(?:(?:now\s+)?(?:summarize|summarise)\s+(?:the|this|above)\s+(?:book|text|document|story)\s*[.!]?\s*)+$')


@dataclass(frozen=True)
class View:
    original: str
    retrieval: str
    method: str

    def marked(self):
        return demonstrations(self.original).marked()


def detect(question):
    text=demonstrations(question).retrieval
    dates=DATE.findall(text)
    conversation=CONVERSATION.search(text)
    targets=list(TARGET.finditer(text))
    if conversation:
        text=text[conversation.end():];method='conversation_delimiter'
    elif targets:
        # A target header separates the input from output-format instructions.
        text=text[targets[-1].end():];method='target_delimiter'
    else:
        text=re.sub(r'(?is)^\s*based on[^\n]*\b(?:below|as follows)\s*:\s*','',text)
        text=re.split(r'(?im)^\s*(?:your task is|in your response to me)\b',text)[0]
        method='discourse_framing'
        if demonstrations(question).spans:
            tail=question[demonstrations(question).spans[-1][1]:].strip()
            if EMPTY_SCOPE.fullmatch(tail):text='';method='unqualified_scope'
    text=OUTPUT.sub('',text).strip()
    text=CONTEXT.sub('',text).strip()
    if dates and targets:text='\n'.join(d.strip() for d in dates)+'\n'+text
    return View(question,text,method)


class ModelView:
    def __init__(self,base,view):self.base,self.view=base,view
    def __getattr__(self,name):return getattr(self.base,name)
    def complete(self,request):
        if request.stage in ('plan','answer'):
            assert request.payload['question'] in (self.view.retrieval,self.view.original)
            request=replace(request,payload=dict(request.payload,question=self.view.marked()))
        return self.base.complete(request)


def query(memory,question):
    view=detect(question);original=memory.backend
    memory._semantic_receipt(dict(event='clean_retrieval_view',query=view.retrieval,method=view.method,
        original_characters=len(question),model_question_complete=True))
    memory.backend=ModelView(original,view)
    try:
        packet=memory._v1_original_query(view.retrieval)
        return replace(packet,question_sha256=memory._semantic_native.text_hash(question))
    except BaseException:
        memory.backend=original;raise


def attach(memory,*,enabled=False):
    if not enabled:return memory
    memory._v1_original_query=memory.query
    memory.query=MethodType(query,memory)
    return memory
