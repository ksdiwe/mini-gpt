import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        
    def forward(self, x): # x: (B, T) --> (B, T, d_model)
        return self.emb(x)
    
class LearnedPositionalEmbedding(nn.Module):
    """GPT-2 style: each position has its own learned vector."""
    def __init__(self, block_size: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(block_size, d_model)
        
    def forward(self, x):
        T = x.size(1)
        positions = torch.arange(T, device=x.device)
        return self.emb(positions)
    
class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, dropout=0.1):
        super().__init__()
        self.tok = TokenEmbedding(vocab_size, d_model)
        self.pos = LearnedPositionalEmbedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.drop(self.tok(x) + self.pos(x))