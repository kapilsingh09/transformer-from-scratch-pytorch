from typing import Any

import torch
import math
from torch import nn
import torch.nn.functional as F


d_model = 512
heads = 8
drop_prob = 0.2
batch_size = 30
max_seq_len = 200
hidden_ffn = 2048
num_layers = 5

def scaled_dot_product(q, k, v, mask=None):
    d_k = q.size()[-1] #for dim 
    scaled = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d_k)
    print(f"scaled.size() : {scaled.size()}")
    if mask is not None:
        print(f"-- ADDING MASK of shape {mask.size()} --") 
        # Broadcasting add. So just the last N dimensions need to match
        scaled += mask
    attention = F.softmax(scaled, dim=-1)
    values = torch.matmul(attention, v)
    return values, attention

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        



class EncoderLayer(nn.Module):
    def __init__(self,d_model,hidden_ffn,heads,drop_prod):
        super(EncoderLayer,self).__init__(self)
        self.


class Encoder(nn.Module):
    def __init__(self,d_model,hidden_ffn,heads,drop_prob,num_layers):
        super().__init__()
        self.layers = nn.Sequential(*[EncoderLayer(d_model,hidden_ffn,heads,drop_prob) for _ in range(num_layers)])

    def forward(self,x):
        x = self.layers(x)
        return x 