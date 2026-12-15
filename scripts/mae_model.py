"""The masked autoencoder (MAE; He et al. 2022, "Masked Autoencoders Are Scalable Vision Learners"),
written out in plain PyTorch so step 17 can choose exactly which patches are hidden.

How MAE works: a 224 x 224 image is cut into 14 x 14 = 196 patches of 16 x 16 pixels. The encoder
(a Vision Transformer) only gets the visible patches; the decoder then predicts the pixels of the
hidden ones. It was trained with 75% of the patches hidden at random.

Two published sets of weights (ViT-Large, both by the authors), downloaded on first use:
  'pixel' - trained to minimize the average pixel error (the paper's method)
  'gan'   - the same with an added adversarial loss, which makes the predictions sharper
"""
import numpy as np
import torch
from torch import nn

URL = 'https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large{}.pth'
SIZE, PATCH, GRID = 224, 16, 14
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim * 4), nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(nn.functional.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn, self.mlp = Attention(dim, heads), Mlp(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, PATCH, PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class MAE(nn.Module):
    # Same layer names as the authors' code (facebookresearch/mae), so their weights load directly
    def __init__(self, dim=1024, depth=24, heads=16, dec_dim=512, dec_depth=8, dec_heads=16):
        super().__init__()
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, GRID * GRID + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.decoder_embed = nn.Linear(dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, GRID * GRID + 1, dec_dim))
        self.decoder_blocks = nn.ModuleList([Block(dec_dim, dec_heads) for _ in range(dec_depth)])
        self.decoder_norm = nn.LayerNorm(dec_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(dec_dim, PATCH * PATCH * 3)

    @torch.no_grad()
    def predict(self, image, hidden):
        """image: (224, 224, 3) in 0..1; hidden: (14, 14) bool. Returns the image with the hidden
        patches replaced by the model's prediction."""
        x = torch.from_numpy((image.astype(np.float32) - MEAN) / STD).permute(2, 0, 1)[None]
        shown = torch.from_numpy(np.flatnonzero(~hidden.ravel()))
        # Encoder: only the visible patches (plus the class token)
        x = (self.patch_embed(x) + self.pos_embed[:, 1:])[:, shown]
        x = torch.cat([self.cls_token + self.pos_embed[:, :1], x], 1)
        for blk in self.blocks:
            x = blk(x)
        x = self.decoder_embed(self.norm(x))
        # Decoder: every patch; hidden ones start as the same learned "mask token"
        full = self.mask_token.repeat(1, GRID * GRID + 1, 1)
        full[:, 0], full[:, shown + 1] = x[:, 0], x[:, 1:]
        full = full + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            full = blk(full)
        pred = self.decoder_pred(self.decoder_norm(full))[0, 1:]                 # (196, 16*16*3)
        pred = pred.reshape(GRID, GRID, PATCH, PATCH, 3).permute(0, 2, 1, 3, 4).reshape(SIZE, SIZE, 3)
        pred = np.clip(pred.numpy() * STD + MEAN, 0, 1)
        big = np.kron(hidden, np.ones((PATCH, PATCH), bool))
        return np.where(big[..., None], pred, image)


def load(kind='pixel'):
    state = torch.hub.load_state_dict_from_url(URL.format('_ganloss' if kind == 'gan' else ''),
                                               map_location='cpu', weights_only=True)['model']
    model = MAE()
    model.load_state_dict(state)
    return model.eval()
