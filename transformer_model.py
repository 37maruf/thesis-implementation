"""
Temporal Transformer architecture — learned positional encoding, crop
scale/bias embeddings, stochastic-depth encoder, attention pooling.

This is an EXACT copy of TemporalYieldTransformer (and its
LearnedPositionalEncoding / StochasticDepthEncoder helpers) from CELL 10
of the training script. Not simplified, not re-derived — it exists only
so a freshly constructed model has the identical parameter shapes
required for torch.load(...) + load_state_dict(...) to succeed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as cfg


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, n_positions, d_model):
        super().__init__()
        self.pos_emb = nn.Embedding(n_positions, d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, x):
        B, T, D = x.shape
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        return x + self.pos_emb(pos_ids)


class StochasticDepthEncoder(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout, n_layers, layer_drop_p=0.10):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                dropout=dropout, activation='gelu', batch_first=True,
                norm_first=True)
            for _ in range(n_layers)
        ])
        self.layer_drop_p = layer_drop_p

    def forward(self, x, src_key_padding_mask=None):
        for layer in self.layers:
            if self.training and self.layer_drop_p > 0 and torch.rand(1).item() < self.layer_drop_p:
                continue
            x = layer(x, src_key_padding_mask=src_key_padding_mask)
        return x


class TemporalYieldTransformer(nn.Module):
    def __init__(self, in_ch, n_crops, d_model=96, nhead=4, dim_ff=192,
                 n_layers=3, dropout=0.25, layer_drop_p=0.10,
                 feat_mask_p=0.10, time_mask_p=0.15, max_len=32):
        super().__init__()
        self.feat_mask_p = feat_mask_p
        self.time_mask_p = time_mask_p

        self.input_proj = nn.Sequential(
            nn.Linear(in_ch, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_enc = LearnedPositionalEncoding(max_len, d_model)
        self.input_drop = nn.Dropout(dropout)

        self.crop_scale = nn.Embedding(n_crops, d_model)
        self.crop_bias = nn.Embedding(n_crops, d_model)
        nn.init.ones_(self.crop_scale.weight)
        nn.init.zeros_(self.crop_bias.weight)

        self.encoder = StochasticDepthEncoder(
            d_model, nhead, dim_ff, dropout, n_layers, layer_drop_p)

        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            d_model, num_heads=nhead, dropout=dropout, batch_first=True)

        fc_h = d_model
        self.fc1 = nn.Linear(d_model, fc_h)
        self.fc2 = nn.Linear(fc_h, fc_h // 2)
        self.fc3 = nn.Linear(fc_h // 2, 1)
        self.skip2 = nn.Linear(d_model, fc_h // 2, bias=False)
        self.drop_fc = nn.Dropout(dropout)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _augment(self, x):
        if not self.training:
            return x
        if self.feat_mask_p > 0:
            fmask = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device)
                      > self.feat_mask_p).float()
            x = x * fmask
        if self.time_mask_p > 0 and x.shape[1] > 3:
            tmask = (torch.rand(x.shape[0], x.shape[1], 1, device=x.device)
                      > self.time_mask_p).float()
            x = x * tmask
        return x

    def encode(self, x_seq, crop_id):
        x = self._augment(x_seq)
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.input_drop(h)

        cidx = torch.full((h.shape[0],), crop_id, dtype=torch.long, device=h.device)
        scale = self.crop_scale(cidx).unsqueeze(1)
        bias = self.crop_bias(cidx).unsqueeze(1)
        h = h * scale + bias

        h = self.encoder(h)

        q = self.pool_query.expand(h.shape[0], -1, -1)
        pooled, _ = self.pool_attn(q, h, h)
        return pooled.squeeze(1)

    def decode(self, emb):
        h1 = F.gelu(self.fc1(emb))
        h1 = self.drop_fc(h1)
        h2 = F.gelu(self.fc2(h1)) + self.skip2(emb)
        return self.fc3(h2).squeeze(-1)

    def forward(self, x_seq, crop_id):
        emb = self.encode(x_seq, crop_id)
        return self.decode(emb), emb


def build_transformer(device):
    """Constructs an untrained TemporalYieldTransformer with the exact
    architecture used in training (from deployment_config.json's
    transformer_arch block). Weights are filled in afterwards via
    load_state_dict."""
    arch = cfg.TRANSFORMER_ARCH
    model = TemporalYieldTransformer(
        in_ch=arch['in_ch'], n_crops=arch['n_crops'], d_model=arch['d_model'],
        nhead=arch['nhead'], dim_ff=arch['dim_ff'], n_layers=arch['n_layers'],
        dropout=arch['dropout'], layer_drop_p=arch['layer_drop_p'],
        max_len=arch['max_len'],
    ).to(device)
    return model
