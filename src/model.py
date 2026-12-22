import math
import torch
import torch.nn as nn

VOCAB_SIZE = 98     # 0..96 plus "=" (97)
N_CLASSES = 97      # labels 0..96
SEQ_LEN = 3         # [a, b, =]


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_heads):
        super().__init__()
        assert n_embd % n_heads == 0, "n_embd must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = n_embd // n_heads

        self.q_proj = nn.Linear(n_embd, n_embd)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = nn.Linear(n_embd, n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        # x: (B, T, n_embd)
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # q, k, v: (B, n_heads, T, head_dim)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)

        # Causal mask: position i can only attend to positions <= i
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        y = attn @ v  # (B, H, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(y)


class MLP(nn.Module):
    def __init__(self, n_embd, mlp_hidden):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, mlp_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_hidden, n_embd)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, n_embd, n_heads, mlp_hidden):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_heads)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, mlp_hidden)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GrokkingTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        n_classes=N_CLASSES,
        seq_len=SEQ_LEN,
        d_model=128,
        n_layers=2,
        n_heads=4,
        mlp_hidden=512,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, mlp_hidden) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, idx):
        # idx: (B, T) with tokens in [0, 97]
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)  # (B, T, d_model)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        last = x[:, -1, :]          # read from the equals / last position
        logits = self.head(last)    # (B, 97)
        return logits


def run_tests():
    torch.manual_seed(0)

    # 1. Embeddings shape
    d_model = 128
    tok = nn.Embedding(VOCAB_SIZE, d_model)
    pos = nn.Embedding(SEQ_LEN, d_model)
    idx = torch.tensor([[1, 2, 97], [96, 0, 97]])
    emb = tok(idx) + pos(torch.arange(SEQ_LEN)).unsqueeze(0)
    assert emb.shape == (2, 3, d_model), f"bad emb shape: {emb.shape}"
    print(f"[1] Embeddings shape: {tuple(emb.shape)} OK")

    # 2. Causal mask test: changing future tokens must not change earlier outputs
    attn = CausalSelfAttention(d_model, 4)
    attn.eval()
    x1 = torch.randn(2, 3, d_model)
    x2 = x1.clone()
    x2[:, 1:, :] = torch.randn(2, 2, d_model)  # change positions 1 and 2, keep pos 0
    y1 = attn(x1)
    y2 = attn(x2)
    assert torch.allclose(y1[:, 0, :], y2[:, 0, :], atol=1e-6), "causal mask failed"
    print("[2] Causal attention mask blocks future positions OK")

    # 3 & 4. Full model forward pass on random tokens
    model = GrokkingTransformer()
    x = torch.randint(0, VOCAB_SIZE, (4, SEQ_LEN))
    logits = model(x)
    assert logits.shape == (4, N_CLASSES), f"bad output shape: {logits.shape}"
    print(f"[3] Full model output shape: {tuple(logits.shape)} OK (expected (4, 97))")

    # 5. Parameter count
    total = sum(p.numel() for p in model.parameters())
    print(f"[4] Total trainable parameters: {total:,}")

    # Optional: breakdown
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        print(f"    {name:10s}: {n:,}")


if __name__ == "__main__":
    run_tests()