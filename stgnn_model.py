"""
ST-GNN architecture — 3-layer FiLM-GAT + 2-layer GRU.

This is an EXACT copy of the STGNNv9 class (and its FiLMGATLayer /
DistrictDisc / GradReverse helpers) from CELL 7 of the training script.
It is not simplified, not re-derived, and not re-initialized with random
weights — it exists only so that a freshly constructed model has the
identical parameter shapes required for torch.load(...) +
load_state_dict(...) to succeed on the trained weight files.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch_geometric.nn import GATConv

from . import config as cfg


def drop_edge(ei, p=0.15, training=True):
    if not training or p == 0:
        return ei
    return ei[:, torch.rand(ei.shape[1], device=ei.device) > p]


def node_mask(x, p=0.10, training=True):
    if not training or p == 0:
        return x
    return x * (torch.rand(x.shape[0], 1, device=x.device) > p).float()


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return g.neg() * ctx.lam, None


class FiLMGATLayer(nn.Module):
    def __init__(self, in_ch, out_ch, n_crops, heads=4, dropout=0.25):
        super().__init__()
        assert out_ch % heads == 0
        self.gat = GATConv(in_ch, out_ch // heads, heads=heads,
                            dropout=dropout, concat=True)
        self.skip = nn.Linear(in_ch, out_ch, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.fs = nn.Embedding(n_crops, out_ch)
        self.fb = nn.Embedding(n_crops, out_ch)
        nn.init.ones_(self.fs.weight)
        nn.init.zeros_(self.fb.weight)
        nn.init.xavier_uniform_(self.skip.weight)

    def forward(self, x, ei, ci):
        h = self.gat(x, ei) + self.skip(x)
        h = self.bn(h)
        cidx = torch.tensor(ci, dtype=torch.long, device=x.device)
        return self.drop(F.elu(h * self.fs(cidx) + self.fb(cidx)))


class DistrictDisc(nn.Module):
    def __init__(self, in_dim, n_dist, h=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, n_dist))

    def forward(self, x, lam=1.0):
        return self.net(GradReverse.apply(x, lam))


class STGNNv9(nn.Module):
    def __init__(self, in_ch, n_crops, n_dist,
                 gcn_h=96, gru_h=192, fc_h=128,
                 dropout=0.25, de_p=0.15, nm_p=0.10,
                 use_2hop=True, use_adv=True):
        super().__init__()
        self.de_p = de_p
        self.nm_p = nm_p
        self.use_2hop = use_2hop
        self.use_adv = use_adv
        self.n_dist = n_dist

        self.proj = nn.Sequential(nn.Linear(in_ch, gcn_h),
                                   nn.LayerNorm(gcn_h), nn.ELU())
        self.g1 = FiLMGATLayer(gcn_h, gcn_h, n_crops, heads=4, dropout=dropout)
        self.g2 = FiLMGATLayer(gcn_h, gcn_h, n_crops, heads=4, dropout=dropout)
        self.g3 = FiLMGATLayer(gcn_h, gcn_h, n_crops, heads=4, dropout=dropout)
        self.skip_final = nn.Linear(gcn_h, gcn_h, bias=False)

        self.gru = nn.GRU(gcn_h, gru_h, batch_first=True,
                           num_layers=2, dropout=dropout)
        self.drop_gru = nn.Dropout(dropout)

        self.fc1 = nn.Linear(gru_h, fc_h)
        self.fc2 = nn.Linear(fc_h, fc_h // 2)
        self.fc3 = nn.Linear(fc_h // 2, 1)
        self.skip2 = nn.Linear(gru_h, fc_h // 2, bias=False)
        self.drop_fc = nn.Dropout(dropout)

        if use_adv:
            self.disc = DistrictDisc(gru_h, n_dist, h=128)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, seq, ei, ei_ext, ci=0):
        embs = []
        for d in seq:
            x = node_mask(d.x, self.nm_p, self.training)
            x0 = self.proj(x)
            e_use = drop_edge(ei_ext if self.use_2hop else ei,
                               self.de_p, self.training)
            h = self.g1(x0, e_use, ci)
            e = drop_edge(ei, self.de_p, self.training)
            h = self.g2(h, e, ci)
            h = self.g3(h, e, ci) + self.skip_final(x0)
            embs.append(h)
        seq_t = torch.stack(embs, dim=1)
        out, _ = self.gru(seq_t)
        return self.drop_gru(out[:, -1, :])

    def decode(self, emb):
        h1 = F.elu(self.fc1(emb))
        h1 = self.drop_fc(h1)
        h2 = F.elu(self.fc2(h1)) + self.skip2(emb)
        return self.fc3(h2).squeeze(-1)

    def forward(self, seq, ei, ei_ext, ci=0, adv_lam=1.0):
        emb = self.encode(seq, ei, ei_ext, ci)
        pred = self.decode(emb)
        disc = (self.disc(emb, adv_lam) if self.use_adv
                else torch.zeros(emb.shape[0], self.n_dist).to(emb.device))
        return pred, disc, emb


def build_stgnn(device):
    """Constructs an untrained STGNNv9 with the exact architecture used in
    training (from deployment_config.json's stgnn_arch block). Weights are
    filled in afterwards via load_state_dict — this function never trains
    or randomly re-initializes a model that gets used for prediction."""
    arch = cfg.STGNN_ARCH
    model = STGNNv9(
        in_ch=arch['in_ch'], n_crops=arch['n_crops'], n_dist=arch['n_dist'],
        gcn_h=arch['gcn_h'], gru_h=arch['gru_h'], fc_h=arch['fc_h'],
        dropout=arch['dropout'], de_p=arch['de_p'], nm_p=arch['nm_p'],
        use_2hop=arch['use_2hop'], use_adv=arch['use_adv'],
    ).to(device)
    return model
