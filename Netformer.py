from Attention import SingleHeadAttention
import torch
import torch.nn as nn
class NetFormer(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN, mode="implicit", rk_order=1):
        super(NetFormer, self).__init__()
        self.attention = SingleHeadAttention(nvar, input_dim, emb_dim, use_LN,
                                             mode=mode, rk_order=rk_order)

    def forward(self, inputs):
        x, attn, sym, antisym, source = self.attention(inputs)
        return x, attn, sym, antisym, source