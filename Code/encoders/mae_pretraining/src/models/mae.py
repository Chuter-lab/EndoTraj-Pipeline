"""Masked Autoencoder (ViT-B/16) for Stage-1 self-supervised pretraining.

A compact, standard MAE (He et al., 2022) built on timm's PatchEmbed/Block. The
encoder is what Stage-2 reuses; the decoder is discarded after pretraining.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block, PatchEmbed
from torch.utils.checkpoint import checkpoint


def _get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = True) -> np.ndarray:
    grid = np.stack(np.meshgrid(np.arange(grid_size), np.arange(grid_size)), axis=0)  # (2,g,g)
    grid = grid.reshape(2, 1, grid_size, grid_size)

    def from_grid_1d(dim, pos):
        omega = np.arange(dim // 2) / (dim / 2.0)
        omega = 1.0 / 10000 ** omega
        out = pos.reshape(-1)[:, None] * omega[None, :]
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    emb = np.concatenate([from_grid_1d(embed_dim // 2, grid[0]),
                          from_grid_1d(embed_dim // 2, grid[1])], axis=1)
    if cls_token:
        emb = np.concatenate([np.zeros([1, embed_dim]), emb], axis=0)
    return emb


class MaskedAutoencoderViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768,
                 n_blocks=12, num_heads=12, decoder_embed_dim=512, decoder_n_blocks=8,
                 decoder_num_heads=16, mlp_ratio=4.0, norm_pix_loss=True,
                 grad_checkpointing=False, pool="cls"):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.norm_pix_loss = norm_pix_loss
        self.grad_checkpointing = grad_checkpointing
        self.pool = pool  # "cls" or "mean" (downstream feature pooling)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True)
                                     for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(embed_dim)

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True)
             for _ in range(decoder_n_blocks)])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans, bias=True)

        self._init_weights(num_patches)

    def _init_weights(self, num_patches):
        gs = int(num_patches ** 0.5)
        self.pos_embed.data.copy_(torch.from_numpy(
            _get_2d_sincos_pos_embed(self.pos_embed.shape[-1], gs)).float().unsqueeze(0))
        self.decoder_pos_embed.data.copy_(torch.from_numpy(
            _get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], gs)).float().unsqueeze(0))
        torch.nn.init.normal_(self.cls_token, std=0.02)
        torch.nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_layer)

    @staticmethod
    def _init_layer(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        p = self.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], self.in_chans, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p ** 2 * self.in_chans)

    def random_masking(self, x, mask_ratio):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones(N, L, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        return x_masked, mask, ids_restore

    def forward_encoder(self, imgs, mask_ratio=0.0):
        x = self.patch_embed(imgs) + self.pos_embed[:, 1:, :]
        if mask_ratio > 0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        else:
            mask = ids_restore = None
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.norm(x), mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        N, L = ids_restore.shape[0], ids_restore.shape[1]
        mask_tokens = self.mask_token.repeat(N, L + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1) + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        return self.decoder_pred(x)[:, 1:, :]

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5
        loss = ((pred - target) ** 2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum()

    def forward(self, imgs, mask_ratio=0.75):
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        return self.forward_loss(imgs, pred, mask), pred, mask

    def pool_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Pool encoder output (B, 1+N, D) to (B, D): CLS token or mean of patch tokens.
        MAE's recipe favors mean-pool for frozen/linear-probe downstream use."""
        return latent[:, 1:].mean(dim=1) if self.pool == "mean" else latent[:, 0]

    @torch.no_grad()
    def encode_features(self, imgs) -> torch.Tensor:
        """Pooled embedding for downstream heads (no masking); pooling per self.pool."""
        latent, _, _ = self.forward_encoder(imgs, mask_ratio=0.0)
        return self.pool_latent(latent)


# Backbone presets so cfg.model.backbone actually selects the encoder size.
_BACKBONES = {
    "vit_base_patch16_224": dict(embed_dim=768, n_blocks=12, num_heads=12),
    "vit_large_patch16_224": dict(embed_dim=1024, n_blocks=24, num_heads=16),
}


def build_mae(backbone: str = "vit_base_patch16_224", img_size: int = 224,
              grad_checkpointing: bool = False, pool: str = "cls") -> MaskedAutoencoderViT:
    if backbone not in _BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; known: {list(_BACKBONES)}")
    return MaskedAutoencoderViT(img_size=img_size, grad_checkpointing=grad_checkpointing,
                                pool=pool, **_BACKBONES[backbone])
