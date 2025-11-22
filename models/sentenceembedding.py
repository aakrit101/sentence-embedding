import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from tokenizer.tokenizer import Tokenizer
import inspect
def mean_pooling(token_embeddings, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
    masked_embeddings = token_embeddings * mask
    sum_embeddings = masked_embeddings.sum(dim=1)
    valid_tokens = mask.sum(dim=1).clamp(min=1e-9)
    return sum_embeddings / valid_tokens

@dataclass
class EmbeddingConfig:
  block_size : int = 256
  vocab_size : int = None
  n_layers : int = 6
  n_embd : int = 384
  n_head : int = 6
  theta : float = 10000.0
  dropout : bool = 0.1
  bias : bool = False
  max_seq_length : int = 2048

class RoPE(nn.Module):
    def __init__(self, head_dim, theta=10000, max_seq_length=2048, dtype=torch.float32):
        super().__init__()
        assert head_dim % 2 == 0
        d_rot = head_dim // 2

        pos = torch.arange(max_seq_length, dtype=dtype)
        idx = torch.arange(d_rot, dtype=dtype)

        freq = theta ** (-idx / d_rot)
        phi = torch.outer(pos, freq)  # (T, d_rot)

        self.register_buffer("cos", phi.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", phi.sin()[None, None, :, :], persistent=False)

    def forward(self, x):
        # x: (B, H, T, D)
        B, H, T, D = x.shape
        d_rot = D // 2

        cos_phi = self.cos[:, :, :T, :]
        sin_phi = self.sin[:, :, :T, :]

        x_even = x[..., 0::2]
        x_odd  = x[..., 1::2]

        x_rot_even = x_even * cos_phi - x_odd * sin_phi
        x_rot_odd  = x_even * sin_phi + x_odd * cos_phi

        return torch.cat([x_rot_even, x_rot_odd], dim=-1)
class SelfAttentionLayer(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config
    self.query = nn.Linear(config.n_embd, config.n_embd, bias = config.bias)
    self.key = nn.Linear(config.n_embd, config.n_embd, bias = config.bias)
    self.value = nn.Linear(config.n_embd, config.n_embd, bias = config.bias)
    self.dropout = nn.Dropout(config.dropout)
    self.output_proj = nn.Linear(config.n_embd, config.n_embd)
    self.rope = RoPE(
        head_dim = config.n_embd // config.n_head,
        theta = config.theta,
        max_seq_length=config.max_seq_length
    )

  def forward(self, x):
    B, T, C = x.size()
    q = self.query(x).view(B, T, self.config.n_head, C // self.config.n_head).transpose(1,2)
    k = self.key(x).view(B, T, self.config.n_head, C // self.config.n_head).transpose(1,2)
    v = self.value(x).view(B, T, self.config.n_head, C // self.config.n_head).transpose(1,2)
    q = self.rope(q)
    k = self.rope(k)
    attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    ##Since this is a encoder model we are not going to use the mask
    attn = F.softmax(attn, dim=-1)
    attn = self.dropout(attn)
    y = attn @ v
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    y = self.output_proj(y)
    return y

class MLP(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config
    self.n_embd = config.n_embd
    self.hidden = int(4 * self.n_embd * 2/3)
    self.gated_layers = nn.Linear(config.n_embd, 2* self.hidden, bias = config.bias)
    self.gelu = nn.SiLU()
    self.wo = nn.Linear(self.hidden, config.n_embd, bias = config.bias)
    self.dropout = nn.Dropout(config.dropout)
  def forward(self, x):
    gated_linear = self.gated_layers(x)
    gated, linear = torch.chunk(gated_linear, 2, dim= -1)
    x  = self.gelu(gated) * linear
    x = self.wo(x)
    x = self.dropout(x)
    return x
class Block(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config
    self.attention = SelfAttentionLayer(config)
    self.MLP = MLP(config)
    self.layernorm1 = nn.RMSNorm(config.n_embd)
    self.layernorm2 = nn.RMSNorm(config.n_embd)
  def forward(self, x):
    x = x + self.attention(self.layernorm1(x))
    x = x + self.MLP(self.layernorm2(x))
    return x
class Embedding(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config
    self.model = nn.ModuleDict(dict(
        word_embeddings = nn.Embedding(config.vocab_size, config.n_embd),
        layernorm = nn.RMSNorm(config.n_embd),
        layer = nn.ModuleList([Block(config) for _ in range(config.n_layers)]),
        dropout = nn.Dropout(config.dropout),
    ))
    self.apply(self.__init__weight)
    ##Applying the scaled init projections for the residual connection
    for pn, p in self.named_parameters():
      if pn.endswith('wo.weight'):
        torch.nn.init.normal_(p, mean = 0.0, std = 0.02/ math.sqrt(2*config.n_layers))

  def __init__weight(self, module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
      torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
      if module.bias is not None:
        torch.nn.init.zeros_(module.bias)

  def get_num_parameters(self, non_embedding = True):
    n_params = sum(p.numel() for p in self.parameters())
    if non_embedding:
      n_params -= self.model.word_embeddings.weight.numel()
    return n_params

  def forward(self, idx, attention_mask = None):
    B,T = idx.size()
    assert T<= self.config.block_size , f"Cannot forward sequence of length {T}, block_size is of size {self.config.block_size}"
    x = self.model.word_embeddings(idx)
    x = self.model.dropout(x)
    for block in self.model.layer:
      x = block(x)
    x = self.model.layernorm(x)
    if attention_mask is None:
      attention_mask = torch.ones((B,T), device = idx.device)
    pooled = mean_pooling(x, attention_mask)
    return pooled
  
  def configure_optimizers(self, weight_decay, learning_rate, device):
    param_dict = {pn:p for pn, p in self.named_parameters()}
    param_dict= {pn:p for pn, p in param_dict.items() if p.requires_grad}

    decay_params = [p for n, p in param_dict.items() if p.dim() >=2]
    non_decay_params = [p for n, p in param_dict.items() if p.dim() <2]

    optim_groups = [
      {'params':decay_params, 'weight_decay': weight_decay},
      {'params':non_decay_params, 'weight_decay': 0.0}
        ]
    num_decay_params = sum(p.numel() for p in decay_params)
    print(f'The number of decayed parameters are {num_decay_params}')
    num_nodecay_params = sum(p.numel() for p in non_decay_params)
    print(f'The number of non decayed paramleters are {num_nodecay_params}')
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    print(f'Using fused Adam{fused_available}')
    use_fused = fused_available and device.startswith("cuda")
    optimizer = torch.optim.AdamW(optim_groups, lr= learning_rate, betas = (0.9, 0.95), eps = 1e-8, fused = use_fused)
    return optimizer