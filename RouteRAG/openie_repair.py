"""Replay only deferred OpenIE stages; never edit original replies or successful records."""
import json,re,time,hashlib,zlib,fcntl
from contextlib import closing
from collections import Counter
from common import BASE,NAMES,read,write,Store,space,corpus
from batch_openie import recover_failed_stage

ESC=re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')
FIELDS={'named_entities':'extracted_entities','triples':'extracted_triples'}

def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate key')
        out[k]=v
    return out

def structured(raw):
    s=raw.strip()
    if s.startswith('```json') and s.endswith('```'):s=s[7:-3].strip()
    if not s.startswith(('[','{')):raise ValueError('prose')
    # Preserve escaped JSON and make only otherwise illegal backslashes literal.
    before=s
    s=ESC.sub(lambda m:m[0] if len(m[0])>1 else '\\\\',s)
    why=['literal_backslash'] if s!=before else []
    for _ in range(64):
        try:return json.loads(s,object_pairs_hook=unique),why
        except json.JSONDecodeError as exc:
            i=exc.pos
            if exc.msg=="Expecting ',' delimiter":
                j=len(s[:i].rstrip())-1
                if j<=0 or s[j]!='"' or not s[j-1].isdigit():raise
                if s[i:i+1] in ('',']','}',',',':'):raise
                if s[i]=='"' and not re.match(r'"\s*[,\]]',s[i:]):raise
                if not re.match(r'[-"0-9A-Za-z×/]',s[i:]):raise
                s=s[:j]+'\\'+s[j:]
                why.append('inch_quote')
            elif exc.msg=='Expecting value' and s[i:i+1]=="'":
                m=re.match(r"""'([^'\\\r\n]{1,256})'(?=\s*[,\]])""",s[i:])
                if not m or not re.search(r'\d"',m[1]):raise
                s=s[:i]+json.dumps(m[1],ensure_ascii=False)+s[i+len(m[0]):]
                why.append('dimension_string')
            else:raise
    raise ValueError('too many edits')

def decode_complete(reply,key,text):
    if reply.get('finish_reason')!='eos':raise ValueError('cut')
    data,why=structured(reply['raw'])
    if isinstance(data,dict):
        if key not in data:raise ValueError('no field')
        data=data[key]
    elif key=='named_entities':why.append('top_level_entities')
    else:raise ValueError('no triples field')
    if not isinstance(data,list) or not data:raise ValueError('no items')
    if key=='triples':
        if not all(isinstance(t,list) and len(t)==3 and all(isinstance(v,str) for v in t) for t in data):
            raise ValueError('bad triple')
    elif all(isinstance(v,str) for v in data):
        if 'top_level_entities' in why:raise ValueError('untyped')
    else:
        values=[]
        for item in data:
            if not isinstance(item,dict):raise ValueError('ambiguous')
            if set(item) in ({'text','type'},{'text','label'}):value=item['text']
            elif 'entity' in item and set(item)<={'entity','type','description'}:value=item['entity']
            else:raise ValueError('ambiguous')
            if not isinstance(value,str) or not value.strip() or value not in text:raise ValueError('not verbatim')
            values.append(value)
        data=values
        why.append('typed_verbatim')
    if not why:raise ValueError('unrecognized')
    return data,'+'.join(sorted(set(why)))

def intact_triples(calls):
    # Retain only fully closed JSON triples inside a single explicit array.
    # Reject truncated responses, adjacent metadata, prose and ambiguous nesting.
    for c in calls:
        if c['finish_reason']!='eos':continue
        s=c['raw'].strip()
        if s.startswith('```json') and s.endswith('```'):s=s[7:-3].strip()
        match=re.fullmatch(r'\{\s*"triples"\s*:\s*\[(.*)\]\s*\}',s,re.S)
        if not match:continue
        body=match[1].strip()
        # Split only at separate lines of peer arrays, not quoted text.
        parts=re.split(r'(?<=\])\s*,[ \t]*\r?\n\s*(?=\[)',body)
        out=[]
        for part in parts:
            try:triple,_=structured(part)
            except ValueError:continue
            if isinstance(triple,list) and len(triple)==3 and all(isinstance(v,str) for v in triple):
                out.append(triple)
        if out:return out
    return []

def repair(row,key,text):
    if key not in FIELDS or not text:return False
    field=FIELDS[key]
    calls=[c for c in row['calls'] if c['field']==key]
    if len(calls)!=2 or any(c.get('finish_reason') not in ('eos','length') for c in calls):return False
    if key=='triples' and not isinstance(row.get('extracted_entities'),list):return False
    if recover_failed_stage(row,key,text):
        why=row['recovery']
    else:
        for n,c in enumerate(calls):
            try:values,reason=decode_complete(c,key,text)
            except ValueError:continue
            row[field]=values
            why=reason+('@retry' if n else '@first')
            break
        else:
            # Mirrors the offline extractors' empty *field*, never a fabricated fact.
            row[field]=intact_triples(calls) if key=='triples' else []
            why='empty_after_cut' if all(c['finish_reason']=='length' for c in calls) else 'empty_after_invalid'
            if row[field]:why='intact_triple_rows'
    row['recovery']=why
    row.setdefault('repair_stages',{})[key]=why
    return True
