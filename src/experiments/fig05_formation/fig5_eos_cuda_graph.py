"""Fixed-size FP32 single-token decoder for small batches of long-tail responses."""
import math
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class DecodeGraph:
    def __init__(self, model, bucket, context=2048, steps=512):
        self.model=model; self.bucket=bucket; self.context=context; self.steps=steps
        self.pos=torch.zeros(bucket,1,dtype=torch.long,device='cuda')
        self.slot=torch.zeros(1,dtype=torch.long,device='cuda'); self.step=self.slot.clone()
        self.current=torch.zeros_like(self.pos)
        self.ended=torch.zeros(bucket,dtype=torch.long,device='cuda')
        self.valid=torch.zeros((bucket,context),dtype=torch.bool,device='cuda'); self.valid[:,0]=True
        self.generated=torch.zeros((bucket,steps),dtype=torch.long,device='cuda')
        self.uniforms=torch.full((bucket,steps),.5,dtype=torch.float64,device='cuda')
        shape=(bucket,model.config.num_key_value_heads,context,model.config.head_dim)
        self.keys=[torch.zeros(shape,device='cuda') for l in model.model.layers]
        self.values=[torch.zeros_like(x) for x in self.keys]
        side=torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.advance(); self.advance()
        torch.cuda.current_stream().wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=side):
            self.advance()

    def advance(self):
        m=self.model.model; b=self.bucket; h=m.embed_tokens(self.current)
        cos,sin=m.rotary_emb(h,self.pos)
        self.valid.index_fill_(1,self.slot,True)
        for i,l in enumerate(m.layers):
            a=l.self_attn; d=a.head_dim; residual=h; x=l.input_layernorm(h)
            q=a.q_norm(a.q_proj(x).view(b,1,-1,d)).transpose(1,2)
            k=a.k_norm(a.k_proj(x).view(b,1,-1,d)).transpose(1,2)
            v=a.v_proj(x).view(b,1,-1,d).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,cos,sin)
            self.keys[i].index_copy_(2,self.slot,k)
            self.values[i].index_copy_(2,self.slot,v)
            g=q.reshape(b,k.size(1),a.num_key_value_groups,d)
            z=F.scaled_dot_product_attention(g,self.keys[i],self.values[i],attn_mask=self.valid[:,None,None,:],
                                             dropout_p=0.0,is_causal=False,scale=a.scaling)
            h=residual+a.o_proj(z.reshape(b,1,-1))
            h=h+l.mlp(l.post_attention_layernorm(h))
        self.last_logits=self.model.lm_head(m.norm(h)[:,0,:]).float()
        cdf=self.last_logits.softmax(-1).cumsum(-1,dtype=torch.float64)
        u=self.uniforms.index_select(1,self.step)
        self.current.copy_(torch.searchsorted(cdf,(u*cdf[:,-1:]).contiguous(),right=True))
        self.generated.index_copy_(1,self.step,self.current)
        self.ended.copy_(torch.where((self.ended==0)&(self.current[:,0]==self.model.config.eos_token_id),
                                     self.step+1,self.ended))
        self.pos.add_(1);self.step.add_(1);self.slot.add_(1)

    def sample(self, *, cache, mask, lengths, logits, u, check_history=None):
        n,steps=u.shape;width=mask.size(1)
        assert n<=self.bucket and steps<=self.steps and width+steps-1<=self.context
        self.valid.zero_();self.valid[:,0]=True;self.valid[:n,:width].copy_(mask)
        for i,l in enumerate(cache.layers):
            self.keys[i][:n,:,:width,:].copy_(l.keys)
            self.values[i][:n,:,:width,:].copy_(l.values)
        self.uniforms[:n,:steps].copy_(u);self.ended.zero_(); self.step.fill_(1);self.slot.fill_(width)
        self.pos.zero_();self.pos[:n].copy_(lengths[:,None]);self.current.zero_()
        cdf=logits.softmax(-1).cumsum(-1,dtype=torch.float64)
        first=torch.searchsorted(cdf,(u[:,:1]*cdf[:,-1:]).contiguous(),right=True)
        self.current[:n].copy_(first);self.generated[:n,:1].copy_(first)
        self.ended[:n].copy_((first[:,0]==self.model.config.eos_token_id).long())
        for j in range(1,steps):
            self.graph.replay()
            if j==1 and check_history is not None:
                ref=torch.tensor(check_history+[int(first[0,0])],device='cuda')[None,:]
                ref=self.model.model(input_ids=ref,use_cache=False).last_hidden_state[:,-1,:]
                error=(self.model.lm_head(ref).float().softmax(-1)-self.last_logits[:1].softmax(-1)).abs().max().item()
                assert error<3e-5,error
            if (j+1)%32==0 and (self.ended[:n]>0).all().item():break
        limits=self.ended[:n].cpu().tolist();arr=self.generated[:n,:steps].cpu().numpy()
        return [arr[i,:(v or steps)].tolist() for i,v in enumerate(limits)]


GRAPHS={}

def sample_small(model,cache,mask,lengths,logits,u,histories,validate):
    bucket=1 << (len(histories)-1).bit_length()
    key=(id(model),bucket)
    if key not in GRAPHS:
        GRAPHS[key]=DecodeGraph(model,bucket)
        validate=True
    return GRAPHS[key].sample(cache=cache,mask=mask,lengths=lengths,logits=logits,u=u,
                              check_history=histories[0] if validate else None)
