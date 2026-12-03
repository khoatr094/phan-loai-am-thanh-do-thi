"""FP32 BEATs inference attention using PyTorch's fused SDPA kernel.

Keep original weights, relative-position gates, and fallback for non-inference
paths. No quantization, token removal, or shortening of the input audio.
"""
import types
import torch
from torch.nn import functional as F


def _forward(self, query, key, value, key_padding_mask=None, incremental_state=None,
             need_weights=True, static_kv=False, attn_mask=None, before_softmax=False,
             need_head_weights=False, position_bias=None):
    if (self.training or need_weights or need_head_weights or before_softmax or
            incremental_state is not None or static_kv or attn_mask is not None or
            key_padding_mask is not None or not self.self_attention or
            self.bias_k is not None or self.add_zero_attn):
        return self._original_forward(query,key,value,key_padding_mask,incremental_state,
                                      need_weights,static_kv,attn_mask,before_softmax,
                                      need_head_weights,position_bias)
    length,batch,dim=query.shape
    packed=F.linear(query,self._packed_weight,self._packed_bias)
    q,k,v=packed.view(length,batch,3,self.num_heads,self.head_dim).unbind(2)
    q,k,v=(tensor.permute(1,2,0,3) for tensor in (q,k,v))
    if self.has_relative_attention_bias and position_bias is None:
        cache_key=(length,batch,query.device,query.dtype)
        if self._position_cache_key!=cache_key:
            bias=self.compute_bias(length,length)
            self._position_cache=bias.unsqueeze(0).expand(batch,-1,-1,-1).reshape(batch*self.num_heads,length,length)
            self._position_cache_key=cache_key
        position_bias=self._position_cache
    bias=None
    if position_bias is not None:
        bias=position_bias.view(batch,self.num_heads,length,length)
        if self.gru_rel_pos:
            gate_a,gate_b=torch.sigmoid(self.grep_linear(q).view(batch,self.num_heads,length,2,4).sum(-1)).chunk(2,dim=-1)
            gate=gate_a*(gate_b*self.grep_a-1.)+2.
            bias=gate*bias
    attended=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=0.)
    attended=attended.permute(2,0,1,3).contiguous().view(length,batch,dim)
    return self.out_proj(attended),None,position_bias


def enable_fast_attention(model):
    count=0
    for layer in model.beats.encoder.layers:
        attention=layer.self_attn
        if hasattr(attention,'_original_forward'):
            continue
        if not (attention.q_head_dim==attention.k_head_dim==attention.head_dim):
            continue
        with torch.no_grad():
            weights=torch.cat([projection.weight for projection in
                               (attention.q_proj,attention.k_proj,attention.v_proj)])
            biases=torch.cat([projection.bias if projection.bias is not None else
                              projection.weight.new_zeros(projection.out_features)
                              for projection in (attention.q_proj,attention.k_proj,attention.v_proj)])
        attention.register_buffer('_packed_weight',weights,persistent=False)
        attention.register_buffer('_packed_bias',biases,persistent=False)
        attention._position_cache_key=None
        attention._position_cache=None
        attention._original_forward=attention.forward
        attention.forward=types.MethodType(_forward,attention)
        count+=1
    return count


def set_fast_attention(model,enabled):
    """Switch only for reference comparisons and performance measurements."""
    for layer in model.beats.encoder.layers:
        attention=layer.self_attn
        if hasattr(attention,'_original_forward'):
            attention.forward=types.MethodType(_forward,attention) if enabled else attention._original_forward
