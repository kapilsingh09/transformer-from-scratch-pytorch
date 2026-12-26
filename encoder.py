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
vocab_size = 823

def scaled_dot_product(q, k, v, mask=None):
    d_k = q.size()[-1] #for dim 
    scaled = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d_k) # esay and stable training 
    print(f"scaled.size() : {scaled.size()}")
    if mask is not None:
        print(f"-- ADDING MASK of shape {mask.size()} --") 
        #200 x 200 -> 30 x 8 x 200 x 200 Broadcasting add. So just the last N dimensions need to match
        scaled += mask
    attention = F.softmax(scaled, dim=-1) #30 x 8 x 200 x 200
    values = torch.matmul(attention, v) #30 x 8 x 200 x 64
    return values, attention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        assert d_model % heads == 0
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads

        self.qkv_layer = nn.Linear(d_model, 3 * d_model)
        self.linear_layer = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        qkv = self.qkv_layer(x)

        qkv = qkv.reshape(
            batch_size, seq_len,
            self.heads, 3 * self.head_dim
        )
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)
        values, attention = scaled_dot_product(q, k, v, mask)
        values = values.permute(0, 2, 1, 3)
        values = values.reshape(batch_size, seq_len, d_model)
        out = self.linear_layer(values)

        return out
class LayerNormalization(nn.Module):
    def __init__(self, parameters_shape, eps=1e-5):
        super().__init__()
        self.parameters_shape=parameters_shape
        self.eps=eps
        self.gamma = nn.Parameter(torch.ones(parameters_shape))
        self.beta =  nn.Parameter(torch.zeros(parameters_shape))

    def forward(self, inputs): #30 x 200 x 512
        dims = [-(i + 1) for i in range(len(self.parameters_shape))]
        mean = inputs.mean(dim=dims, keepdim=True) #[-1]
        var = ((inputs - mean) ** 2).mean(dim=dims, keepdim=True) # 30 x 200 x 1
        std = (var + self.eps).sqrt()
        y = (inputs - mean) / std
        out = self.gamma * y  + self.beta
        return out

class PositionwiseFeedForward(nn.Module):

    def __init__(self, d_model, hidden, drop_prob=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

# tok_emd = self.embedding(x)
# pos_emd =  self.pos_embedding(x)
#  self.embedding = nn.Embedding(vocab_size, d_model)
# self.pos_embedding = nn.Embedding(max_seq_len, d_model)
class EncoderLayer(nn.Module):

    def __init__(self, d_model, hidden_ffn, heads, drop_prob):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, heads)

        self.norm1 = LayerNormalization([d_model])
        self.dropout1 = nn.Dropout(drop_prob)

        self.ffn = PositionwiseFeedForward(
            d_model, hidden_ffn, drop_prob
        )

        self.norm2 = LayerNormalization([d_model])
        self.dropout2 = nn.Dropout(drop_prob)

    def forward(self, x,mask=None):

        residual_x = x

        x = self.attention(x,mask=None)
        x = self.dropout1(x)
        x = self.norm1(x + residual_x)

        residual_x = x

        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + residual_x)

        return x

class Encoder(nn.Module):

    def __init__(self, d_model, hidden_ffn,
                 heads, drop_prob, num_layers):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(drop_prob)
        self.layers = nn.Sequential(*[
            EncoderLayer(d_model, hidden_ffn, heads, drop_prob)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        tok_emb = self.embedding(x)
        pos_emb = self.pos_embedding(positions)

        x = tok_emb + pos_emb
        x = self.dropout(x)
        x = self.layers(x)

        return x


encoder = Encoder(d_model, hidden_ffn, heads, drop_prob, num_layers)
     