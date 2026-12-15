import hashlib
import json
import re
from common import BASE,NAMES,Store,corpus,read,space,splits,write

def decode_object(decoder,text,recover_inches):
    start=0
    while True:
        try:
            return decoder.raw_decode(text)[0]
        except json.JSONDecodeError as error:
            # A numeric inch mark inside a name can look like a closing quote.
            # Only escape the specific mark reported by the decoder, then reparse.
            if error.msg != "Expecting ',' delimiter":
                raise
            # An inch mark can precede a model year or the closing quote itself.
            following=text[error.pos:error.pos+1]
            if following.isalpha() or (recover_inches and following.isdigit()):
                marker=re.search(r'(?<=\d)"[ \t]+\Z',text[start:error.pos])
            elif recover_inches and re.match(r'"\s*[,\]]',text[error.pos:]):
                marker=re.search(r'(?<=\d)"\Z',text[start:error.pos])
            else:
                raise
            if marker is None:
                raise
            pos=start+marker.start()
            text=text[:pos]+'\\'+text[pos:]
            start=pos+2

def parse(raw,key,*,recover_inches=False):
    decoder=json.JSONDecoder()
    for i,char in enumerate(raw):
        if char!='{':continue
        try:value=decode_object(decoder,raw[i:],recover_inches)[key]
        except (ValueError,KeyError,TypeError):continue
        if not isinstance(value,list):continue
        if key=='triples':
            # Upstream filters malformed rows individually. Keep the original reply in calls.
            return [v for v in value if isinstance(v,list) and len(v)==3 and all(isinstance(s,str) for s in v)]
        elif key=='named_entities':
            names=[item.get('entity') if isinstance(item,dict) else item for item in value]
            if all(isinstance(name,str) for name in names):return names
    raise ValueError(f'Invalid OpenIE model output for {key}')
