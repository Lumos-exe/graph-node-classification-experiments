import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from common import S

class CachedOnly:
    def __init__(self,**kwargs):pass
    def batch_openie(self,chunks):
        if chunks:raise RuntimeError('The OpenIE cache does not cover the requested documents')
        return {},{}

class LocalLLM:
    def __init__(self,model):
        self.model=model
        self.calls=[]
    def infer(self,messages,**kwargs):
        result=self.model.generate(messages)
        self.calls.append(dict(messages=messages,**result))
        return result['raw'],{},False

class E5:
    embedding_model_name='e5-base-v2'
    def __init__(self):
        path=S/'models/e5-base-v2'
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.encoder=AutoModel.from_pretrained(path,local_files_only=True).to('cuda').eval()
    @torch.inference_mode()
    def batch_encode(self,texts,instruction='',**kwargs):
        if isinstance(texts,str):texts=[texts]
        prefix='query: ' if instruction else 'passage: '
        arrays=[]
        for i in range(0,len(texts),16):
            x=self.tokenizer([prefix+t for t in texts[i:i+16]],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            mask=x.attention_mask.unsqueeze(-1)
            emb=(self.encoder(**x).last_hidden_state*mask).sum(1)/mask.sum(1)
            arrays.append(torch.nn.functional.normalize(emb.float(),dim=1).cpu().numpy())
        return np.concatenate(arrays) if arrays else np.zeros((0,768),dtype=np.float32)

def get_llm(config):
    return current_llm

def get_encoder(**kwargs):
    return lambda **kwargs:current_encoder
