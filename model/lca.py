import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearCausalAttention(nn.Module):
    def __init__(self, channel, key_dim=64, value_dim=64, heads=8, phi='elu', use_gumbel=True):
        super().__init__()
        self.heads = heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.use_gumbel = use_gumbel

        self.to_q = nn.Conv2d(channel, key_dim * heads, kernel_size=1)
        self.to_k = nn.Conv2d(channel, key_dim * heads, kernel_size=1)
        self.to_v = nn.Conv2d(channel, value_dim * heads, kernel_size=1)

        self.to_out = nn.Conv2d(value_dim * heads, channel, kernel_size=1)

        # if phi == 'relu':
        #     self.phi = lambda x: F.relu(x)
        # elif phi == 'elu':
        #     self.phi = lambda x: F.elu(x) + 1
        # else:
        #     raise NotImplementedError()

    # def _zero_diag(self, T):
    #     # T: (..., d, d)
    #     return T - torch.diag_embed(torch.diagonal(T, dim1=-2, dim2=-1))

    def _sample_gumbel(self, shape, eps=1e-20):
        U = torch.rand(shape).clamp(min=eps)
        return -torch.log(-torch.log(U + eps) + eps)

    def _gumbel_sigmoid(self, logits, temperature=0.5, hard=False):
        gumbel_noise = self._sample_gumbel(logits.shape).to(logits.device)
        y = torch.sigmoid((logits + gumbel_noise) / temperature) * 0.9
        if hard:
            return (y > temperature).float()

        # y = self._zero_diag(y) # 대각행렬 제거
        return y

    def forward(self, x, temperature=0.5, hard=False):
        B, C, H, W = x.shape
        N = H * W

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(lambda t: t.reshape(B, self.heads, -1, N), (q, k, v))
        q, k = map(lambda x: x * (self.key_dim ** -0.25), (q, k))

        # phi_q = self.phi(q)
        # phi_k = self.phi(k)

        soft_k = F.softmax(k, dim=-1)
        soft_q = F.softmax(q, dim=-2)

        A = torch.einsum('bhdn,bhen->bhde', soft_k, v)  # raw attention logits

        # Optional: Apply Gumbel-Sigmoid
        if self.use_gumbel:
            A = self._gumbel_sigmoid(A, temperature=temperature, hard=hard)

        out = torch.einsum('bhdn,bhde->bhen', soft_q, A)
        out = out.reshape(B, -1, H, W)
        out = self.to_out(out)

        return out, A


class LCAModule(nn.Module):
    def __init__(self, dim=768, heads=8, mlp_ratio=4, use_gumbel=True):
        super().__init__()

        # 1. Pre-Norm (최신 Transformer 트렌드)
        self.norm1 = nn.LayerNorm(dim)

        # 2. LCA Module (Global Semantic Mapping)
        self.attn = LinearCausalAttention(
            channel=dim,
            key_dim=dim // heads,
            value_dim=dim // heads,
            heads=heads,
            use_gumbel=use_gumbel
        )

        # 3. Post-Attention Norm & MLP (Local Feature Refinement)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(mlp_hidden_dim, dim, 1)
        )

    def forward(self, x, temperature=0.5, hard=False):
        """
        x: (B, C, H, W) -> DINOv2에서 나온 2D Feature Map
        """
        # --- [Step 1] Global Attention Path ---
        # LayerNorm을 위해 (B, C, H, W) -> (B, H, W, C) 변환
        res = x
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)

        # LCA 적용 (A는 시각화나 규제용으로 활용 가능)
        attn_out, A = self.attn(x_norm, temperature=temperature, hard=hard)
        x = res + attn_out  # Residual Connection 1

        # --- [Step 2] Local MLP Path ---
        res = x
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm2(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)

        mlp_out = self.mlp(x_norm)
        x = res + mlp_out  # Residual Connection 2

        return x, A


class LCABlock(nn.Module):
    def __init__(self, dim=768, num_blocks=2):
        super().__init__()
        # 여러 층을 쌓아 도메인 변환 능력을 강화할 수 있습니다.
        self.blocks = nn.ModuleList([
            LCAModule(dim=dim) for _ in range(num_blocks)
        ])

    def forward(self, x, temperature=0.5):
        all_attention_maps = []
        for block in self.blocks:
            x, A = block(x, temperature=temperature)
            all_attention_maps.append(A)
        return x, all_attention_maps