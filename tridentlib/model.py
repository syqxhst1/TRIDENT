# coding = utf-8
"""
TRIDENT model.

Encoder : a permutation-invariant Transformer over sensor tokens
          [FourierFeatures(coord_i) ; value_i]  ->  latent code z (handles any
          number/placement of sensors; forward=dense sensors, inverse=sparse).
Decoder : query coordinate -> FourierFeatures -> FiLM(z)-modulated MLP ->
          (u_hat, log_var).  Differentiable in the query coord, so the PDE
          residual of the reconstructed field is available anywhere.

Turning physics off (no residual loss, no refinement) reduces TRIDENT to a
Senseiver-style neural-field reconstructor -- our data-only ablation/baseline.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


class FourierFeatures(nn.Module):
    def __init__(self, in_dim, n_freq=64, scale=5.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(in_dim, n_freq, generator=g) * scale)

    def forward(self, x):
        p = 2 * np.pi * (x @ self.B)
        return torch.cat([torch.sin(p), torch.cos(p)], -1)

    @property
    def out_dim(self):
        return 2 * self.B.shape[1]


class SensorEncoder(nn.Module):
    def __init__(self, d, H=128, n_freq=64, scale=5.0, layers=3, heads=4):
        super().__init__()
        self.ff = FourierFeatures(d, n_freq, scale, seed=0)
        self.inp = nn.Linear(self.ff.out_dim + 1, H)
        enc = nn.TransformerEncoderLayer(H, heads, 2 * H, batch_first=True, dropout=0.0)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.out = nn.Linear(H, H)

    def forward(self, sc, sv):
        # sc: (B,S,d) coords, sv: (B,S,1) values
        tok = torch.cat([self.ff(sc), sv], -1)
        h = self.tr(self.inp(tok))
        return self.out(h.mean(1))                     # (B,H)


class FiLMBlock(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.lin = nn.Linear(H, H)
        self.mod = nn.Linear(H, 2 * H)

    def forward(self, h, z):
        gb = self.mod(z)                               # (B,2H)
        g, b = gb.chunk(2, -1)
        g = g.unsqueeze(1); b = b.unsqueeze(1)         # (B,1,H)
        return h + torch.tanh(g * self.lin(h) + b)


class FieldDecoder(nn.Module):
    def __init__(self, d, H=128, n_freq=64, scale=5.0, blocks=4):
        super().__init__()
        self.ff = FourierFeatures(d, n_freq, scale, seed=1)
        self.inp = nn.Linear(self.ff.out_dim + H, H)
        self.blocks = nn.ModuleList([FiLMBlock(H) for _ in range(blocks)])
        self.head_u = nn.Linear(H, 1)
        self.head_lv = nn.Linear(H, 1)

    def forward(self, z, x):
        # z: (B,H) ; x: (Q,d) shared query grid  -> (B,Q,1),(B,Q,1)
        ffx = self.ff(x)                                   # (Q,F)
        Q = ffx.shape[0]; B = z.shape[0]
        zc = z.unsqueeze(1).expand(-1, Q, -1)              # (B,Q,H)  direct conditioning
        ffb = ffx.unsqueeze(0).expand(B, -1, -1)           # (B,Q,F)
        h = self.inp(torch.cat([ffb, zc], -1))
        for blk in self.blocks:
            h = blk(h, z)
        return self.head_u(h), self.head_lv(h)


class Trident(nn.Module):
    def __init__(self, d, H=128, n_freq=64, scale=5.0, enc_layers=3, dec_blocks=4):
        super().__init__()
        self.enc = SensorEncoder(d, H, n_freq, scale, enc_layers)
        self.dec = FieldDecoder(d, H, n_freq, scale, dec_blocks)

    def encode(self, sc, sv):
        return self.enc(sc, sv)

    def decode(self, z, x):
        return self.dec(z, x)

    def forward(self, sc, sv, x):
        z = self.encode(sc, sv)
        u, lv = self.decode(z, x)
        return u, lv, z

    def field_fn(self, z_b):
        """Return u_fn: (M,d)->(M,1) for ONE field's latent z_b (H,), for the
        PDE residual (differentiable in the query coordinate)."""
        z = z_b.unsqueeze(0)
        def u_fn(x):
            u, _ = self.dec(z, x)
            return u[0]
        return u_fn

    def count_params(self):
        return count_params(self)


# --------------------------------------------------------------------------- #
# TRIDENT-IP: spatially-anchored inducing-point conditional neural field.
# Differences from the base model (mean-pooled single vector + FiLM):
#   1) L latent tokens, each bound to a LEARNABLE spatial anchor coordinate
#      (inducing points, in the sparse-GP sense) -- spatial capacity instead of
#      a single global summary.
#   2) Distance-biased cross-attention on both sides: attention logits get
#      -||x_q - anchor||^2 / tau (tau learnable per head), marrying the
#      locality prior of classical interpolation with learned attention.
#   3) Multi-scale Fourier features (parallel scales) against spectral bias.
# The per-sample latent is a (L, H) tensor, so test-time latent refinement
# (innovation 2) carries over unchanged.
# --------------------------------------------------------------------------- #
def _sqdist(a, b):
    """Smooth squared distance (autograd-safe at zero distance, unlike cdist**2
    whose sqrt derivative is NaN at coincident points -- this matters because the
    continuous PDE residual differentiates the decoder w.r.t. the query coords)."""
    return ((a.unsqueeze(-2) - b.unsqueeze(-3)) ** 2).sum(-1)


class _BXA(nn.Module):
    """Pre-norm cross-attention block with squared-distance logit bias."""

    def __init__(self, H, heads=4):
        super().__init__()
        self.h = heads; self.dk = H // heads
        self.q = nn.Linear(H, H); self.k = nn.Linear(H, H); self.v = nn.Linear(H, H)
        self.o = nn.Linear(H, H)
        self.log_tau = nn.Parameter(torch.ones(heads))
        self.n1 = nn.LayerNorm(H); self.n2 = nn.LayerNorm(H)
        self.ff = nn.Sequential(nn.Linear(H, 2 * H), nn.GELU(), nn.Linear(2 * H, H))

    def forward(self, xq, xkv, d2):
        B, Nq, H = xq.shape; Nk = xkv.shape[1]
        q = self.q(self.n1(xq)).view(B, Nq, self.h, self.dk).transpose(1, 2)
        k = self.k(xkv).view(B, Nk, self.h, self.dk).transpose(1, 2)
        v = self.v(xkv).view(B, Nk, self.h, self.dk).transpose(1, 2)
        att = q @ k.transpose(-1, -2) / self.dk ** 0.5
        if d2.dim() == 2:
            d2 = d2.unsqueeze(0)
        tau = torch.nn.functional.softplus(self.log_tau).view(1, -1, 1, 1) + 1e-3
        att = att - torch.clamp(d2.unsqueeze(1) / tau, max=60.0)
        out = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, Nq, H)
        xq = xq + self.o(out)
        return xq + self.ff(self.n2(xq))


class TridentIP(nn.Module):
    ARCH = "ip"

    def __init__(self, d, H=128, L=32, n_freq=32, scales=(1.0, 4.0, 16.0), heads=4, use_bias=True):
        super().__init__()
        self.IN_DIM = d
        self.ffs = nn.ModuleList([FourierFeatures(d, n_freq, s, seed=10 + i)
                                  for i, s in enumerate(scales)])
        fdim = sum(f.out_dim for f in self.ffs)
        self.sens_in = nn.Linear(fdim + 1, H)
        enc = nn.TransformerEncoderLayer(H, heads, 2 * H, batch_first=True, dropout=0.0)
        self.selfenc = nn.TransformerEncoder(enc, 2)
        g = torch.Generator().manual_seed(7)
        self.anchors = nn.Parameter(torch.rand(L, d, generator=g) * 1.4 - 0.2)
        self.lat0 = nn.Parameter(torch.randn(L, H, generator=g) * 0.02)
        self.anc_in = nn.Linear(fdim, H)
        self.enc_x = nn.ModuleList([_BXA(H, heads) for _ in range(2)])
        self.q_in = nn.Linear(fdim, H)
        self.dec_x = nn.ModuleList([_BXA(H, heads) for _ in range(2)])
        self.head_u = nn.Linear(H, 1)
        self.head_lv = nn.Linear(H, 1)
        self.use_bias = use_bias

    def _ff(self, x):
        return torch.cat([f(x) for f in self.ffs], -1)

    def encode(self, sc, sv):
        B = sc.shape[0]
        tok = self.selfenc(self.sens_in(torch.cat([self._ff(sc), sv], -1)))
        z = (self.lat0 + self.anc_in(self._ff(self.anchors))).unsqueeze(0).expand(B, -1, -1)
        d2 = _sqdist(self.anchors.unsqueeze(0).expand(B, -1, -1), sc)
        if not self.use_bias:
            d2 = d2 * 0
        for blk in self.enc_x:
            z = blk(z, tok, d2)
        return z

    def decode(self, z, x):
        B = z.shape[0]
        hq = self.q_in(self._ff(x)).unsqueeze(0).expand(B, -1, -1)
        d2 = _sqdist(x, self.anchors)
        if not self.use_bias:
            d2 = d2 * 0
        for blk in self.dec_x:
            hq = blk(hq, z, d2)
        return self.head_u(hq), self.head_lv(hq)

    def forward(self, sc, sv, x):
        z = self.encode(sc, sv)
        u, lv = self.decode(z, x)
        return u, lv, z

    def field_fn(self, z_b):
        z = z_b.unsqueeze(0)

        def u_fn(x):
            u, _ = self.decode(z, x)
            return u[0]
        return u_fn

    def count_params(self):
        return count_params(self)
class TridentDASG(TridentIP):
    """TRIDENT-IP with density-adaptive spectral gating on the query path."""
    ARCH = "ip_dasg"

    def __init__(self, d, learnable_ff=True, gate=True, **kw):
        super().__init__(d, **kw)
        if learnable_ff:
            self.ffs = nn.ModuleList([
                LearnableFourierFeatures(d, f.B.shape[1], 1.0, seed=10 + i)
                for i, f in enumerate(self.ffs)])
            with torch.no_grad():                     # keep the multi-scale init
                for f_new, s in zip(self.ffs, kw.get("scales", (1.0, 4.0, 16.0))):
                    f_new.B.mul_(s)
        self.use_gate = gate
        self.n_bands = len(self.ffs)
        self.band_dims = [f.out_dim for f in self.ffs]
        self.gate_net = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, self.n_bands))
        self._sc = None

    def encode(self, sc, sv):
        self._sc = sc.detach()                        # remember the layout
        return super().encode(sc, sv)

    def _gains(self, x):
        """Per-band gains in (0,2) from [log sensor count, log distance to the
        nearest sensor]. Gain 1 everywhere recovers the ungated model."""
        if not self.use_gate or self._sc is None:
            return None
        with torch.no_grad():
            sc0 = self._sc[0]
            dmin = torch.cdist(x, sc0).min(1).values.clamp_min(1e-4)
            S = torch.tensor(float(sc0.shape[0]), device=x.device)
            feat = torch.stack([torch.log(S).expand_as(dmin) / 5.0,
                                torch.log(dmin) / 5.0], -1)
        return 2.0 * torch.sigmoid(self.gate_net(feat))          # (Q, n_bands)

    def _ff_gated(self, x):
        parts = [f(x) for f in self.ffs]
        g = self._gains(x)
        if g is None:
            return torch.cat(parts, -1)
        return torch.cat([p * g[:, i: i + 1] for i, p in enumerate(parts)], -1)

    def decode(self, z, x):
        B = z.shape[0]
        hq = self.q_in(self._ff_gated(x)).unsqueeze(0).expand(B, -1, -1)
        d2 = _sqdist(x, self.anchors)
        if not self.use_bias:
            d2 = d2 * 0
        for blk in self.dec_x:
            hq = blk(hq, z, d2)
        return self.head_u(hq), self.head_lv(hq)


# --------------------------------------------------------------------------- #
# SE-gated learnable Fourier features (our channel-attention coordinate code).
#
# Prior art we build on and cite: random Fourier features (Rahimi & Recht
# 2007), Fourier feature networks (Tancik et al. 2020), learnable Fourier
# positional encodings (Li et al. 2021), squeeze-and-excitation channel
# attention (Hu et al. 2018). Our encoding makes the Fourier projection matrix
# LEARNABLE per scale, treats the multi-band feature vector as CHANNELS, and
# applies squeeze-and-excitation to them: global-average squeeze over tokens,
# a bottleneck-MLP excitation giving one gain per channel, multiplied back,
# with a residual add of the ungated features. The network thus reweights
# coordinate-frequency channels per input instead of using a fixed spectrum.
# --------------------------------------------------------------------------- #
class LearnableFourierFeatures(nn.Module):
    """FourierFeatures with a trainable projection matrix B (Li et al. 2021)."""

    def __init__(self, in_dim, n_freq=32, scale=5.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.B = nn.Parameter(torch.randn(in_dim, n_freq, generator=g) * scale)

    def forward(self, x):
        p = 2 * np.pi * (x @ self.B)
        return torch.cat([torch.sin(p), torch.cos(p)], -1)

    @property
    def out_dim(self):
        return 2 * self.B.shape[1]


class SEChannelGate(nn.Module):
    """Squeeze-and-excitation over feature channels (Hu et al. 2018) with a
    residual connection. (...,C) -> global-avg squeeze -> bottleneck MLP ->
    per-channel gains in (0,2) -> multiply -> add back. Initialised at gain 1
    (identity-ish start)."""

    def __init__(self, C, r=8):
        super().__init__()
        h = max(4, C // r)
        self.fc1 = nn.Linear(C, h)
        self.fc2 = nn.Linear(h, C)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        squeeze = x.reshape(-1, x.shape[-1]).mean(0)
        gain = 2.0 * torch.sigmoid(self.fc2(F.gelu(self.fc1(squeeze))))
        return x + x * gain


class PyramidGate(nn.Module):
    """Pyramidal Gated Attention (PGA) -- our multi-scale channel attention.

    Standard squeeze-and-excitation uses ONE bottleneck ratio, so it can only
    model channel dependencies at a single granularity. PGA squeezes once
    (global average over tokens) but then runs THREE parallel excitation
    branches with different bottleneck widths (C/2, C/4, C/8): the wide branch
    captures fine, near-pairwise channel relations, the narrow branch captures
    coarse, global grouping. Their per-channel gains are fused by a learned
    convex combination and applied multiplicatively, followed by a residual
    add. Reduces to SE when the branch weights collapse to one branch, so it is
    a strict generalisation; the extra cost is a few thousand parameters.
    """

    def __init__(self, C, ratios=(2, 4, 8)):
        super().__init__()
        self.branches = nn.ModuleList()
        for r in ratios:
            h = max(4, C // r)
            b = nn.Sequential(nn.Linear(C, h), nn.GELU(), nn.Linear(h, C))
            nn.init.zeros_(b[-1].weight); nn.init.zeros_(b[-1].bias)   # gain=1 start
            self.branches.append(b)
        self.fuse = nn.Parameter(torch.zeros(len(ratios)))            # softmax -> uniform

    def forward(self, x):
        squeeze = x.reshape(-1, x.shape[-1]).mean(0)                  # (C,)
        w = torch.softmax(self.fuse, 0)                              # (n_branch,)
        gate = sum(w[i] * br(squeeze) for i, br in enumerate(self.branches))
        gain = 2.0 * torch.sigmoid(gate)                            # (C,) in (0,2)
        return x + x * gain                                         # residual reweight


class TridentSE(TridentIP):
    """TRIDENT-IP with learnable Fourier features + SE channel attention on the
    coordinate encoding (shared by encoder and decoder via _ff)."""
    ARCH = "ip_se"

    def __init__(self, d, learnable_ff=True, se=True, gate_type="se", se_r=8, **kw):
        super().__init__(d, **kw)
        scales = kw.get("scales", (1.0, 4.0, 16.0))
        # store learnable projection matrices B_s (one per scale); gating acts on
        # the concatenated PHASES p = x B_s (BEFORE sin/cos), then sin/cos is
        # applied to the gated phases -- i.e. a learned frequency-selection.
        self.Bs = nn.ParameterList()
        for i, f in enumerate(self.ffs):
            g = torch.Generator().manual_seed(10 + i)
            B = torch.randn(d, f.B.shape[1], generator=g)
            if learnable_ff:
                B = B * (scales[i] if i < len(scales) else 1.0)
                self.Bs.append(nn.Parameter(B))
            else:
                B = f.B.detach().clone()
                self.register_buffer(f"_Bfix{i}", B)
                self.Bs.append(None)
        self.learnable_ff = learnable_ff
        self.use_se = se
        n_phase = sum(f.B.shape[1] for f in self.ffs)      # gate over PHASES
        if not se:
            self.se = None
        elif gate_type == "pga":
            self.se = PyramidGate(n_phase)
        else:
            self.se = SEChannelGate(n_phase, se_r)

    def _ff(self, x):
        phases = []
        for i, f in enumerate(self.ffs):
            B = self.Bs[i] if self.learnable_ff else getattr(self, f"_Bfix{i}")
            phases.append(2 * np.pi * (x @ B))
        p = torch.cat(phases, -1)                          # (..., n_phase)
        if self.use_se:
            p = self.se(p)                                 # gate the phases
        return torch.cat([torch.sin(p), torch.cos(p)], -1)



def build_model(arch, d, **kw):
    if arch == "ip":
        return TridentIP(d, **kw)
    if arch == "ip_pga":          # ours: learnable Fourier + Pyramidal Gated Attention
        return TridentSE(d, learnable_ff=True, se=True, gate_type="pga", **kw)
    if arch == "ip_se":           # ablation: single-branch SE (standard)
        return TridentSE(d, learnable_ff=True, se=True, gate_type="se", **kw)
    if arch == "ip_learnff":      # ablation: learnable FF only, no SE
        m = TridentSE(d, learnable_ff=True, se=False, **kw); m.ARCH = "ip_learnff"; return m
    if arch == "ip_se_fixff":     # ablation: SE on top of FIXED Fourier features
        m = TridentSE(d, learnable_ff=False, se=True, **kw); m.ARCH = "ip_se_fixff"; return m
    if arch == "ip_nobias":       # ablation: anchors kept, distance bias removed
        m = TridentIP(d, use_bias=False, **kw); m.ARCH = "ip_nobias"; return m
    if arch == "ip_1scale":       # ablation: single Fourier scale
        m = TridentIP(d, scales=(5.0,), **kw); m.ARCH = "ip_1scale"; return m
    if arch == "senseiver":
        return SenseiverLite(d, **kw)
    if arch == "anp":
        return ANPLite(d, **kw)
    if arch == "deeponet":
        return DeepONet(d, **kw)
    return Trident(d, **kw)


# --------------------------------------------------------------------------- #
# Published-method baselines, reimplemented at matched capacity & protocol.
# --------------------------------------------------------------------------- #
class SenseiverLite(nn.Module):
    """Senseiver-style Perceiver IO (Santos et al., Nat. Mach. Intell. 2023):
    cross-attention into a learned latent ARRAY (no spatial anchors), latent
    self-attention, then queries cross-attend to the latents. Single-scale
    Fourier features, no distance bias -- i.e. TRIDENT-IP minus our additions."""
    ARCH = "senseiver"

    def __init__(self, d, H=128, L=32, n_freq=64, heads=4):
        super().__init__()
        self.IN_DIM = d
        self.ff = FourierFeatures(d, n_freq, 5.0, seed=11)
        fdim = self.ff.out_dim
        self.sens_in = nn.Linear(fdim + 1, H)
        self.lat0 = nn.Parameter(torch.randn(L, H) * 0.02)
        self.enc_x = _BXA(H, heads)
        lyr = nn.TransformerEncoderLayer(H, heads, 2 * H, batch_first=True, dropout=0.0)
        self.lat_self = nn.TransformerEncoder(lyr, 2)
        self.dec_x = nn.ModuleList([_BXA(H, heads) for _ in range(2)])
        self.q_in = nn.Linear(fdim, H)
        self.head_u = nn.Linear(H, 1)
        self.head_lv = nn.Linear(H, 1)

    def encode(self, sc, sv):
        B = sc.shape[0]
        tok = self.sens_in(torch.cat([self.ff(sc), sv], -1))
        z = self.lat0.unsqueeze(0).expand(B, -1, -1)
        zero = torch.zeros(B, z.shape[1], tok.shape[1], device=sc.device)
        z = self.enc_x(z, tok, zero)
        return self.lat_self(z)

    def decode(self, z, x):
        B = z.shape[0]
        hq = self.q_in(self.ff(x)).unsqueeze(0).expand(B, -1, -1)
        zero = torch.zeros(hq.shape[1], z.shape[1], device=x.device)
        for blk in self.dec_x:
            hq = blk(hq, z, zero)
        return self.head_u(hq), self.head_lv(hq)

    def forward(self, sc, sv, x):
        z = self.encode(sc, sv)
        u, lv = self.decode(z, x)
        return u, lv, z

    def count_params(self):
        return count_params(self)


class ANPLite(nn.Module):
    """Attentive Neural Process (Kim et al., 2019) style: queries cross-attend
    DIRECTLY to the sensor tokens (no latent bottleneck), standard attention."""
    ARCH = "anp"

    def __init__(self, d, H=128, n_freq=64, heads=4):
        super().__init__()
        self.IN_DIM = d
        self.ff = FourierFeatures(d, n_freq, 5.0, seed=12)
        fdim = self.ff.out_dim
        self.sens_in = nn.Linear(fdim + 1, H)
        lyr = nn.TransformerEncoderLayer(H, heads, 2 * H, batch_first=True, dropout=0.0)
        self.selfenc = nn.TransformerEncoder(lyr, 2)
        self.q_in = nn.Linear(fdim, H)
        self.dec_x = nn.ModuleList([_BXA(H, heads) for _ in range(3)])
        self.head_u = nn.Linear(H, 1)
        self.head_lv = nn.Linear(H, 1)

    def encode(self, sc, sv):
        return self.selfenc(self.sens_in(torch.cat([self.ff(sc), sv], -1)))

    def decode(self, z, x):
        B = z.shape[0]
        hq = self.q_in(self.ff(x)).unsqueeze(0).expand(B, -1, -1)
        zero = torch.zeros(hq.shape[1], z.shape[1], device=x.device)
        for blk in self.dec_x:
            hq = blk(hq, z, zero)
        return self.head_u(hq), self.head_lv(hq)

    def forward(self, sc, sv, x):
        z = self.encode(sc, sv)
        u, lv = self.decode(z, x)
        return u, lv, z

    def count_params(self):
        return count_params(self)


class VCNN(nn.Module):
    """Voronoi-CNN (Fukami et al., Nat. Mach. Intell. 2021): the field grid is
    filled with each pixel's NEAREST-sensor value (Voronoi tessellation) plus a
    sensor mask channel; a CNN maps this image to the full field. 2D grids only."""
    ARCH = "vcnn"

    def __init__(self, ch=48):
        super().__init__()
        import torch.nn.functional as F  # noqa
        self.e1 = nn.Sequential(nn.Conv2d(2, ch, 5, padding=2), nn.GELU(),
                                nn.Conv2d(ch, ch, 5, padding=2), nn.GELU())
        self.d1 = nn.Sequential(nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1), nn.GELU(),
                                nn.Conv2d(2 * ch, 2 * ch, 3, padding=1), nn.GELU())
        self.d2 = nn.Sequential(nn.Conv2d(2 * ch, 4 * ch, 3, stride=2, padding=1), nn.GELU(),
                                nn.Conv2d(4 * ch, 4 * ch, 3, padding=1), nn.GELU())
        self.u2 = nn.ConvTranspose2d(4 * ch, 2 * ch, 2, stride=2)
        self.m2 = nn.Sequential(nn.Conv2d(4 * ch, 2 * ch, 3, padding=1), nn.GELU())
        self.u1 = nn.ConvTranspose2d(2 * ch, ch, 2, stride=2)
        self.m1 = nn.Sequential(nn.Conv2d(2 * ch, ch, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, img):
        import torch.nn.functional as F
        H, W = img.shape[-2:]
        ph, pw = (-H) % 4, (-W) % 4
        x = F.pad(img, (0, pw, 0, ph), mode="replicate")
        e1 = self.e1(x); d1 = self.d1(e1); d2 = self.d2(d1)
        u2 = self.m2(torch.cat([self.u2(d2), d1], 1))
        u1 = self.m1(torch.cat([self.u1(u2), e1], 1))
        y = self.out(u1)
        return y[..., :H, :W]

    def count_params(self):
        return count_params(self)


# --------------------------------------------------------------------------- #
# Neural-operator baselines (grid-based). Used for FNO (data-only) and PINO
# (FNO + PDE residual loss), following Li et al. Sparse sensors are lifted to a
# grid image by nearest-sensor (Voronoi) fill plus a mask channel, the standard
# adaptation of grid operators to sensor-based reconstruction.
# --------------------------------------------------------------------------- #
class SpectralConv2d(nn.Module):
    def __init__(self, in_c, out_c, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        sc = 1.0 / (in_c * out_c)
        self.w1 = nn.Parameter(sc * torch.randn(in_c, out_c, m1, m2, 2))
        self.w2 = nn.Parameter(sc * torch.randn(in_c, out_c, m1, m2, 2))

    @staticmethod
    def _mul(a, b):
        return torch.einsum("bixy,ioxy->boxy", a, torch.view_as_complex(b))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x, norm="ortho")
        out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1,
                          dtype=torch.cfloat, device=x.device)
        m1 = min(self.m1, H // 2); m2 = min(self.m2, W // 2 + 1)
        out[:, :, :m1, :m2] = self._mul(xf[:, :, :m1, :m2], self.w1[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = self._mul(xf[:, :, -m1:, :m2], self.w2[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(H, W), norm="ortho")


class FNO2d(nn.Module):
    """Fourier Neural Operator (Li et al. 2021) over the Voronoi-filled sensor
    image. Identical I/O contract to VCNN, so it shares the grid trainer."""
    ARCH = "fno"

    def __init__(self, width=20, modes=12, depth=4, in_c=4):
        super().__init__()
        self.lift = nn.Conv2d(in_c, width, 1)
        self.sp = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(depth)])
        self.pw = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, img):
        B, _, H, W = img.shape
        gx = torch.linspace(0, 1, H, device=img.device).view(1, 1, H, 1).expand(B, 1, H, W)
        gy = torch.linspace(0, 1, W, device=img.device).view(1, 1, 1, W).expand(B, 1, H, W)
        x = self.lift(torch.cat([img, gx, gy], 1))
        for sp, pw in zip(self.sp, self.pw):
            x = F.gelu(sp(x) + pw(x))
        return self.proj(x)

    def count_params(self):
        return count_params(self)


class DeepONet(nn.Module):
    """DeepONet (Lu et al.) / PI-DeepONet (Wang et al. 2021) backbone: a branch
    net encodes readings at a FIXED sensor layout, a trunk net encodes the query
    coordinate, and the prediction is their inner product. With a residual term
    on the trunk output this is PI-DeepONet."""
    ARCH = "deeponet"

    def __init__(self, d, n_sensors=100, p=128, H=256, n_freq=32):
        super().__init__()
        self.IN_DIM = d
        self.n_sensors = n_sensors
        self.branch = nn.Sequential(nn.Linear(n_sensors, H), nn.Tanh(),
                                    nn.Linear(H, H), nn.Tanh(), nn.Linear(H, p))
        self.ff = FourierFeatures(d, n_freq, 5.0, seed=7)
        self.trunk = nn.Sequential(nn.Linear(self.ff.out_dim, H), nn.Tanh(),
                                   nn.Linear(H, H), nn.Tanh(), nn.Linear(H, p), nn.Tanh())
        self.b0 = nn.Parameter(torch.zeros(1))
        self.log_var = nn.Parameter(torch.zeros(1))

    def encode(self, sc, sv):
        v = sv.squeeze(-1)
        if v.shape[-1] != self.n_sensors:      # pad/trim to the fixed layout
            v = F.pad(v, (0, self.n_sensors - v.shape[-1])) if v.shape[-1] < self.n_sensors \
                else v[..., :self.n_sensors]
        return self.branch(v)

    def decode(self, z, x):
        t = self.trunk(self.ff(x))
        if z.dim() == 1:
            z = z.unsqueeze(0)
        u = z @ t.T + self.b0
        lv = self.log_var + torch.zeros_like(u)   # broadcast (not a view of a leaf)
        return u.unsqueeze(-1), lv.unsqueeze(-1)

    def forward(self, sc, sv, x):
        z = self.encode(sc, sv)
        u, lv = self.decode(z, x)
        return u, lv, z

    def count_params(self):
        return count_params(self)

