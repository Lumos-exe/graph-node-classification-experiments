import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig
from common import S

class Model:
    def __init__(self):
        path = S/'models/Qwen3.5-4B'
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.lm = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16,
                      attn_implementation='sdpa',local_files_only=True).to('cuda').eval()

    @torch.inference_mode()
    def generate(self,messages,temp=0.,stop_line=False):
        text=self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=self.tok(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
        size=ids.shape[1]
        if size>14336:
            ids=torch.cat((ids[:,:7168],ids[:,-7168:]),dim=1)
        eos=self.lm.generation_config.eos_token_id
        config=GenerationConfig(max_new_tokens=2048,eos_token_id=eos,pad_token_id=self.tok.pad_token_id,
                                do_sample=temp>0,**({'temperature':temp,'top_p':.9} if temp else {}))
        # The author's planning/action roles stop at the first newline.
        params={'stop_strings':['\n'],'tokenizer':self.tok} if stop_line else {}
        result=self.lm.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=config,
                                logits_to_keep=1,**params)[0,ids.shape[1]:].tolist()
        raw=self.tok.decode(result,skip_special_tokens=True)
        return dict(raw=raw,input_tokens=size,input_truncated=size>14336,output_tokens=len(result),
                    finish_reason=('eos' if result[-1] in (eos if isinstance(eos,list) else [eos]) else
                                   'newline' if stop_line and '\n' in raw else 'length'))
