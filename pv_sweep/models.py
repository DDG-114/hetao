from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = ("tcn", "tcn_attn", "patch", "multi_patch", "cross_patch", "inverted", "mixer",
            "gru", "lstm", "dense", "decomp", "hierarchical", "spectral")


def mlp(width, hidden, output, dropout):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, output))


class DenseBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(nn.LayerNorm(width), mlp(width, 2 * width, width, dropout))

    def forward(self, x):
        return x + self.branch(x)


class TemporalConv(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        h = F.pad(self.norm(x).transpose(1, 2), (2 * self.dilation, 0))
        return x + self.out(self.conv(h).transpose(1, 2))


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.ffn = DenseBlock(width, dropout)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.)
        return self.ffn(x + self.projection(h.transpose(1, 2).reshape(b, t, c)))


class MixerBlock(nn.Module):
    def __init__(self, tokens, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.time = mlp(tokens, max(16, 2 * tokens), tokens, dropout)
        self.channel = DenseBlock(width, dropout)

    def forward(self, x):
        h = self.time(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return self.channel(x + h)


class Encoder(nn.Module):
    def __init__(self, family, features, history, width, depth, patch, dropout, heads):
        super().__init__()
        self.family = family
        self.patch = min(history, patch)
        self.second_patch = min(history, self.patch * 4)
        self.frequency = min(32, history // 2 + 1)
        tokens = history // self.patch
        self.norm = nn.LayerNorm(width)
        if family.startswith("tcn"):
            self.read = nn.Linear(features, width)
            self.blocks = nn.Sequential(*(TemporalConv(width, 2 ** (i % 7), dropout) for i in range(depth)))
        elif family in {"gru", "lstm"}:
            rnn = nn.GRU if family == "gru" else nn.LSTM
            self.rnn = rnn(features, width, num_layers=depth, dropout=dropout if depth > 1 else 0., batch_first=True)
        elif family in {"patch", "multi_patch", "cross_patch", "mixer"}:
            self.read = nn.Linear(features * self.patch, width)
            if family == "multi_patch":
                self.coarse = nn.Linear(features * self.second_patch, width)
                tokens += history // self.second_patch
            self.position = nn.Parameter(torch.empty(1, tokens, width))
            nn.init.normal_(self.position, std=.02)
            if family == "mixer":
                self.blocks = nn.Sequential(*(MixerBlock(tokens, width, dropout) for _ in range(depth)))
            else:
                self.blocks = nn.Sequential(*(AttentionBlock(width, heads, dropout) for _ in range(depth)))
        elif family == "inverted":
            self.read = nn.Linear(history, width)
            self.position = nn.Parameter(torch.empty(1, features, width))
            nn.init.normal_(self.position, std=.02)
            self.blocks = nn.Sequential(*(AttentionBlock(width, heads, dropout) for _ in range(depth)))
        else:
            if family == "decomp":
                self.read = nn.Linear(history, width)
                self.trend = nn.Linear(history, width)
            elif family == "hierarchical":
                self.read = nn.Linear(features * (1 + 4 + 16), width)
            elif family == "spectral":
                self.read = nn.Linear(features * self.frequency * 2, width)
            else:
                self.read = nn.Linear(features * history, width)
            self.blocks = nn.Sequential(*(DenseBlock(width, dropout) for _ in range(depth)))

    @staticmethod
    def patches(x, size):
        count = x.shape[1] // size
        return x[:, -size * count:].unfold(1, size, size).flatten(2)

    def forward(self, x):
        family = self.family
        if family in {"gru", "lstm"}:
            h, _ = self.rnn(x)
            h = h[:, -4:]
        elif family.startswith("tcn"):
            h = self.blocks(self.read(x))
        elif family in {"patch", "multi_patch", "cross_patch", "mixer"}:
            h = self.read(self.patches(x, self.patch))
            if family == "multi_patch":
                h = torch.cat((h, self.coarse(self.patches(x, self.second_patch))), dim=1)
            h = self.blocks(h + self.position.to(h.dtype))
        elif family == "inverted":
            h = self.read(x.transpose(1, 2))
            h = self.blocks(h + self.position.to(h.dtype))
        elif family == "decomp":
            history = x.transpose(1, 2)
            smooth = F.avg_pool1d(F.pad(history, (12, 12), mode="replicate"), 25, stride=1)
            h = self.blocks(self.read(history - smooth) + self.trend(smooth))
        elif family == "hierarchical":
            history = x.transpose(1, 2)
            pooled = [F.adaptive_avg_pool1d(history, steps).flatten(1) for steps in (1, 4, 16)]
            h = self.blocks(self.read(torch.cat(pooled, -1))).unsqueeze(1)
        elif family == "spectral":
            spectrum = torch.fft.rfft(x.float(), dim=1, norm="ortho")[:, :self.frequency]
            h = self.blocks(self.read(torch.view_as_real(spectrum).flatten(1))).unsqueeze(1)
        else:
            h = self.blocks(self.read(x.flatten(1))).unsqueeze(1)
        return self.norm(h)


class Forecast(nn.Module):
    def __init__(self, spec, input_width, future_width, stations):
        super().__init__()
        width = spec.width
        heads = next(x for x in (8, 4, 2, 1) if width % x == 0)
        self.site = nn.Embedding(stations, width)
        self.encoder = Encoder(spec.family, input_width, spec.history, width, spec.depth,
                               spec.patch, spec.dropout, heads)
        self.direct = nn.Linear(width, spec.horizon)
        self.attn_pool = nn.Linear(width, 1) if spec.family == "tcn_attn" else None
        self.cross = nn.MultiheadAttention(width, heads, dropout=spec.dropout,
                                           batch_first=True) if spec.family == "cross_patch" else None
        decode_width = min(width, 256)
        self.future = nn.Linear(future_width, width if self.cross is not None else decode_width)
        self.combine = nn.Linear(width, decode_width)
        self.decode = mlp(decode_width, decode_width, 1, spec.dropout)
        self.clip = spec.clip
        if spec.residual != "direct":
            for head in (self.direct, self.decode[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, past, future, baseline, station):
        h = self.encoder(past)
        context = .5 * (h[:, -1] + h.mean(dim=1))
        if self.attn_pool is not None:
            weights = torch.softmax(self.attn_pool(h).float(), dim=1).to(h.dtype)
            context = (weights * h).sum(dim=1)
        context = context + self.site(station).to(context.dtype)
        covariates = self.future(future)
        if self.cross is not None:
            query = covariates + context[:, None]
            attended, _ = self.cross(query, h, h, need_weights=False)
            decoder = self.combine(query + attended)
        else:
            decoder = covariates + self.combine(context)[:, None]
        p = baseline + self.direct(context).float() + self.decode(decoder).squeeze(-1).float()
        if self.clip == "daylight":
            p = p.masked_fill(future[..., 5] < .005, 0.)
        return p

    def predict(self, batch):
        return self(batch.past, batch.future, batch.baseline, batch.site).clamp(0, 1.1)
