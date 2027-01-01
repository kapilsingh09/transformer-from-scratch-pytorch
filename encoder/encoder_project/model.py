import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "qa_model_experimental.pt"


def scaled_dot_product(q, k, v, mask=None):
    scaled = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))

    if mask is not None:
        mask = mask.to(device=scaled.device)
        if mask.dtype == torch.bool:
            if mask.dim() == 2:
                if mask.shape == (q.size(0), k.size(-2)):
                    mask = mask[:, None, None, :]
                else:
                    mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scaled = scaled.masked_fill(~mask, float("-inf"))
        else:
            scaled = scaled + mask

    attention = F.softmax(scaled, dim=-1)
    return torch.matmul(attention, v), attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.qkv_layer = nn.Linear(d_model, 3 * d_model)
        self.linear_layer = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        qkv = self.qkv_layer(x)
        qkv = qkv.reshape(batch_size, seq_len, self.heads, 3 * self.head_dim)
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)
        values, _ = scaled_dot_product(q, k, v, mask)
        values = values.permute(0, 2, 1, 3).contiguous()
        values = values.reshape(batch_size, seq_len, d_model)
        return self.linear_layer(values)


class LayerNormalization(nn.Module):
    def __init__(self, parameters_shape, eps=1e-5):
        super().__init__()
        if isinstance(parameters_shape, int):
            parameters_shape = (parameters_shape,)
        self.parameters_shape = tuple(parameters_shape)
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(parameters_shape))
        self.beta = nn.Parameter(torch.zeros(parameters_shape))

    def forward(self, inputs):
        dims = [-(i + 1) for i in range(len(self.parameters_shape))]
        mean = inputs.mean(dim=dims, keepdim=True)
        variance = ((inputs - mean) ** 2).mean(dim=dims, keepdim=True)
        normalized = (inputs - mean) / (variance + self.eps).sqrt()
        return self.gamma * normalized + self.beta


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, hidden, drop_prob=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, hidden_ffn, heads, drop_prob):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, heads)
        self.norm1 = LayerNormalization([d_model])
        self.dropout1 = nn.Dropout(drop_prob)
        self.ffn = PositionwiseFeedForward(d_model, hidden_ffn, drop_prob)
        self.norm2 = LayerNormalization([d_model])
        self.dropout2 = nn.Dropout(drop_prob)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.dropout1(self.attention(x, mask=mask)))
        return self.norm2(x + self.dropout2(self.ffn(x)))


class Encoder(nn.Module):
    def __init__(
        self,
        d_model,
        hidden_ffn,
        heads,
        drop_prob,
        num_layers,
        vocab_size,
        max_seq_len,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(drop_prob)
        self.layers = nn.Sequential(
            *[
                EncoderLayer(d_model, hidden_ffn, heads, drop_prob)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, mask=None):
        if x.dim() != 2:
            raise ValueError("x must have shape (batch_size, seq_len)")
        if x.size(1) > self.max_seq_len:
            raise ValueError(
                f"Sequence length {x.size(1)} exceeds max_seq_len "
                f"{self.max_seq_len}"
            )

        positions = torch.arange(x.size(1), device=x.device)
        x = self.dropout(self.embedding(x) + self.pos_embedding(positions))
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class QAModel(nn.Module):
    def __init__(self, encoder, d_model):
        super().__init__()
        self.encoder = encoder
        self.qa_head = nn.Linear(d_model, 2)

    def forward(self, input_ids, attention_mask):
        encoded = self.encoder(input_ids, mask=attention_mask.bool())
        start, end = self.qa_head(encoded).split(1, dim=-1)
        return start.squeeze(-1), end.squeeze(-1)


def load_qa_system():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]
    tokenizer = AutoTokenizer.from_pretrained(
        PROJECT_DIR,
        local_files_only=True,
        use_fast=True,
    )
    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError(
            "Tokenizer vocabulary does not match the model checkpoint."
        )

    encoder = Encoder(**config)
    model = QAModel(encoder, config["d_model"])
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return {"model": model, "tokenizer": tokenizer, "device": device}


def answer_question(qa_system, question, context):
    if not question:
        raise ValueError("Enter a question.")
    if not context:
        raise ValueError("Enter a context passage.")

    model = qa_system["model"]
    tokenizer = qa_system["tokenizer"]
    device = qa_system["device"]
    encoding = tokenizer(
        question,
        context,
        max_length=model.encoder.max_seq_len,
        truncation="only_second",
        padding="max_length",
        return_offsets_mapping=True,
    )
    context_positions = [
        index
        for index, sequence_id in enumerate(encoding.sequence_ids())
        if sequence_id == 1 and encoding["offset_mapping"][index][1]
        > encoding["offset_mapping"][index][0]
    ]
    if not context_positions:
        raise ValueError(
            "The question is too long to leave any context tokens for an answer."
        )

    input_ids = torch.tensor([encoding["input_ids"]], device=device)
    attention_mask = torch.tensor([encoding["attention_mask"]], device=device)
    with torch.no_grad():
        start_logits, end_logits = model(input_ids, attention_mask)

    start_scores = start_logits[0, context_positions]
    start_index_in_context = start_scores.argmax().item()
    start_position = context_positions[start_index_in_context]
    end_candidates = [
        position
        for position in context_positions
        if start_position <= position < start_position + 30
    ]
    end_scores = end_logits[0, end_candidates]
    end_position = end_candidates[end_scores.argmax().item()]

    char_start = encoding["offset_mapping"][start_position][0]
    char_end = encoding["offset_mapping"][end_position][1]
    answer = context[char_start:char_end].strip()
    if not answer:
        raise ValueError("The model could not find an answer in this context.")
    return answer


QA_SYSTEM = load_qa_system()
