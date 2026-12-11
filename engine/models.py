"""Torch side of the chart model, built from the single bundle file (bms_chart.safetensors):

  * the audio encoder (third_party.sheetsage2_refined.encoder.MERTEncoder) with LoRA adapters on the attention
    projections of every Conformer block,
  * the learned mix of its 25 hidden states, the 1024 -> 512 projection and the bar features of two bar heads, which
    together give the decoder's encoder memory (25 Hz, 512-d),
  * the beat head (beat / downbeat probabilities -> tempo map) and the tempo-change head (where scroll gimmicks and
    STOPs go; it reads the request's tempo-gimmick condition through the head's `extra` input).

The MLX decoder tensors (prefix "mlx.") and the calibration tables (metadata) live in the same file.
"""
import json
import math

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from third_party.sheetsage2_refined import heads as H
from third_party.sheetsage2_refined.encoder import MERTEncoder

# Condition-vector slots fed to the tempo-change head (per frame): tempo-gimmick present value and its given flag,
# tempo-gimmick strength and its given flag, level / 40.
SOFLAN_COND_IDX = (4, 17, 12, 25, 0)
SOFLAN_NX = len(SOFLAN_COND_IDX)


class LoRA(nn.Module):
    """Low-rank update B A x * alpha / r."""

    def __init__(self, fin, fout, r, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(r, fin))
        self.B = nn.Parameter(torch.zeros(fout, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


class LoRALinear(nn.Module):
    def __init__(self, base, lora):
        super().__init__()
        self.base = base
        self._lora = [lora]  # registered on the owner module (owner.elora.*), not on the encoder

    def forward(self, x):
        return self.base(x) + self._lora[0](x)


def install_encoder_lora(encoder, owner, r, alpha):
    """LoRA on attention q, k, v, out of every Conformer block; the adapters are registered as owner.elora."""
    owner.elora = nn.ModuleDict()
    for i, layer in enumerate(encoder.layers):
        for name in ("q", "k", "v", "out"):
            base = getattr(layer.attn, name)
            lora = LoRA(base.in_features, base.out_features, r, alpha).to(base.weight.device)
            owner.elora[f"L{i:02d}_{name}"] = lora
            setattr(layer.attn, name, LoRALinear(base, lora))


def build_head(st, extra):
    """FrameHead from a state dict, sized from its tensors."""
    binary = st["binary.weight"].shape[0] if "binary.weight" in st else len(H.BINARY)
    mixes = st["mix"].shape[0] if st["mix"].dim() == 2 else 1
    layers = sum(1 for k in st if k.startswith("rnn.weight_ih_l") and not k.endswith("_reverse"))
    head = H.FrameHead(hidden=st["inp.weight"].shape[0], binary=binary, bar="bar.weight" in st, mixes=mixes,
                       rnn_layers=layers, detail="detail.weight" in st, distill="distill.weight" in st,
                       offset="offset.weight" in st, unit="unit.weight" in st, melody="melody.weight" in st,
                       line="line.weight" in st, extra=st["extra.weight"].shape[1] if "extra.weight" in st else extra)
    missing, unexpected = head.load_state_dict(st, strict=False)
    assert set(missing) <= {"extra.weight", "extra.bias", "key.weight", "key.bias"} and not unexpected, (missing, unexpected)
    return head.eval().requires_grad_(False)


def assemble(values, weights, extras):
    """25 encoder states -> (layer mix [B, M, 1024], bar facts [B, M, 43]); sequential sum in layer order."""
    if len(values) != 25 or len(weights) != 25:
        raise ValueError("exactly 25 encoder states required")
    mixed = values[0] * weights[0]
    for state, weight in zip(values[1:-1], weights[1:-1]):
        mixed = mixed + state * weight
    full = mixed + values[-1] * weights[-1]
    facts = extras.probabilities(values, folds=None)
    if full.shape[-1] != 1024 or facts.shape != (*full.shape[:2], 43):
        raise ValueError("unexpected encoder feature shape")
    return full, facts


def reconstruct(full, facts, projection, extras):
    """Layer mix + bar facts -> encoder memory (projection + bar-feature projection)."""
    memory = projection(full)
    added = extras.projection(facts.to(extras.projection.weight.dtype)).to(memory.dtype)
    return memory + added


def load(path, dev):
    """Bundle file -> dict(encode, fv, beat_head, sof_head, cal, tcal, lora_owner) on torch device `dev`."""
    f = safe_open(str(path), "pt")
    md = f.metadata()
    keys = list(f.keys())
    part = lambda p: {k[len(p):]: f.get_tensor(k) for k in keys if k.startswith(p)}
    lora = json.loads(md["lora"])

    states = MERTEncoder()
    owner = nn.Module()
    install_encoder_lora(states, owner, lora["rank"], lora["alpha"])
    states.load_state_dict(part("enc."), strict=True)
    owner.elora.load_state_dict(part("elora."), strict=True)
    logits = part("elayer.")["logits"]
    projection = nn.Linear(1024, 512); projection.load_state_dict(part("eproj."), strict=True)
    bar = part("bar.")
    heads = [build_head({k[len(f"heads.{i}."):]: v for k, v in bar.items() if k.startswith(f"heads.{i}.")}, 0)
             for i in range(2)]
    extras = H.BarFeatures(heads); extras.load_state_dict(bar, strict=True)
    beat_head = build_head(part("beat."), 0)
    sof_head = build_head(part("sof."), SOFLAN_NX)

    to = lambda mdl: mdl.to(dev).eval().requires_grad_(False)
    states, projection, extras, beat_head, sof_head = map(to, (states, projection, extras, beat_head, sof_head))
    for lo in owner.elora.values():
        lo.to(dev)
    logits = logits.to(dev)
    layer_w = logits.softmax(0)

    @torch.no_grad()
    def encode(wave, M, micro):
        """[B, M * HOP] waves -> encoder memory [B, M, 512] (fp32)."""
        out = []
        for w in wave.split(micro):
            values = states(w.to(dev))
            mix, facts = assemble(values, layer_w, extras)
            out.append(reconstruct(mix, facts, projection, extras).float())
            del values
        return torch.cat(out)[:, :M]

    fv = dict(states=states, projection=projection, extras=extras)
    return dict(encode=encode, fv=fv, beat_head=beat_head, sof_head=sof_head,
                cal=json.loads(md["mixcal"]), tcal=json.loads(md["tagcal"]), lora_owner=owner)
