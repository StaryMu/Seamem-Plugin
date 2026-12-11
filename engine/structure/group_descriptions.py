"""One query-blind Group Description protocol for all structural groups."""
import math
import re

from chart_common import canonical,digest

INSTRUCTION=('These passages are one group from a memory, in source order. '
    'Describe what they have in common, what they contain, and any sequence of events in order. '
    'Name recurring entities. Use only these passages; no outside knowledge.')


def word_limit(member_tokens):
    return max(30,min(200,math.ceil(.02*member_tokens)))


def semantic(group,text,member_tokens):
    return dict(stage='group_description',instruction=INSTRUCTION,payload=dict(
        group=group,passage=text,description_word_limit=word_limit(member_tokens),
        output_schema=dict(description='nonempty string within description_word_limit',
                           entities='array of strings occurring in the supplied passages')))


def validate_response(response,member_text,limit):
    if not isinstance(response,dict) or set(response)!={'description','entities'}:
        return ['schema']
    errors=[]
    text,entities=response['description'],response['entities']
    if not isinstance(text,str) or not text.strip() or len(text.split())>limit:
        errors.append('description_length')
    if not isinstance(entities,list) or any(not isinstance(e,str) or not e.strip() for e in entities):
        return errors+['entities_schema']
    normalized=' '.join(member_text.split()).casefold()
    for entity in entities:
        term=' '.join(entity.split()).casefold()
        pattern=(r'(?<!\w)' if term[0].isalnum() else '')+re.escape(term)+(r'(?!\w)' if term[-1].isalnum() else '')
        if re.search(pattern,normalized) is None:
            errors.append('ungrounded_entity:'+entity)
    return errors


def bind(response,request,snapshot_hash,member_refs,member_text,*,attempt=0):
    if attempt not in (0,1):
        raise ValueError('Only one regeneration is allowed')
    errors=validate_response(response,member_text,request['payload']['description_word_limit'])
    return dict(snapshot_hash=snapshot_hash,request_sha256=digest(canonical(request)),
        member_refs=member_refs,response=response,errors=errors,attempt=attempt,
        status='regenerate_once' if errors and attempt==0 else 'flagged' if errors else 'accepted',
        routing_only=True,raw_source_fact_certified=False)


def merge_requests(group,children,member_tokens,count_tokens):
    """One extra 8-to-1 level only when the root description input exceeds 8k."""
    if any(child.get('status')!='accepted' for child in children):
        raise ValueError('Do not merge missing or ungrounded children')
    texts=[child['response']['description'] for child in children]
    text='\n\n'.join(texts)
    if count_tokens(text)<=8000:
        return dict(final=semantic(group,text,member_tokens),intermediate=[])
    chunks=[texts[i:i+8] for i in range(0,len(texts),8)]
    return dict(final=None,intermediate=[semantic(dict(group,merge_batch=i),
        '\n\n'.join(chunk),member_tokens) for i,chunk in enumerate(chunks)],
        final_after_intermediate=True,extra_levels=1)
