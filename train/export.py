"""Export model.pt to docs/model.bin (int8, per-row scales) and check how much
the quantisation costs on held-out text."""
import json, math, struct
import numpy as np
import torch
import torch.nn as nn
from train import Model, encode, evaluate, V

m = Model()
m.load_state_dict(torch.load("model.pt"))
m.eval()
H = m.gru.hidden_size
sd = {k: v.detach().numpy().astype(np.float32) for k, v in m.state_dict().items()}

# fold the embedding into the input projection: one row of 3H per character
gi = sd["emb.weight"] @ sd["gru.weight_ih_l0"].T + sd["gru.bias_ih_l0"]
mats = {"gi": gi, "whh": sd["gru.weight_hh_l0"], "wo": sd["head.weight"]}
vecs = {"bhh": sd["gru.bias_hh_l0"], "bo": sd["head.bias"], "h0": sd["h0"].reshape(-1)}


def q8(a):
    s = np.abs(a).max(1) / 127 + 1e-12
    q = np.clip(np.round(a / s[:, None]), -127, 127).astype(np.int8)
    return s.astype(np.float32), q


header = {"V": V, "H": H, "sections": []}
blobs, off = [], 0
deq = {}
for name, a in mats.items():
    s, q = q8(a)
    deq[name] = q.astype(np.float32) * s[:, None]
    b = s.tobytes() + q.tobytes()
    b += b"\0" * (-len(b) % 4)
    header["sections"].append({"name": name, "kind": "q8", "rows": a.shape[0], "cols": a.shape[1], "offset": off})
    blobs.append(b); off += len(b)
for name, a in vecs.items():
    b = a.tobytes()
    header["sections"].append({"name": name, "kind": "f32", "rows": a.shape[0], "cols": 1, "offset": off})
    blobs.append(b); off += len(b)
hj = json.dumps(header).encode()
hj += b" " * (-len(hj) % 4)
with open("../docs/model.bin", "wb") as f:
    f.write(struct.pack("<I", len(hj)) + hj + b"".join(blobs))
print("wrote", 4 + len(hj) + off, "bytes")

# quantised eval: rebuild a torch model from the dequantised tensors
va = encode(open("corpus_val.txt").read())
print("float  val bpc %.3f top1 %.1f%%" % (lambda r: (r[0], r[1] * 100))(evaluate(m, va, 50000)))
# exact check: run the folded int8 recurrence in numpy on 50k chars
x = va[:50001]
Gi, Whh, Wo = deq["gi"], deq["whh"], deq["wo"]
bhh, bo = vecs["bhh"], vecs["bo"]
h = vecs["h0"].copy()
nll, hit = 0.0, 0
sig = lambda v: 1 / (1 + np.exp(-v))
for t in range(50000):
    g = Gi[x[t]]; r_ = Whh @ h + bhh
    r = sig(g[:H] + r_[:H]); z = sig(g[H:2*H] + r_[H:2*H]); n = np.tanh(g[2*H:] + r * r_[2*H:])
    h = (1 - z) * n + z * h
    lo = Wo @ h + bo
    lo -= lo.max(); p = np.exp(lo); p /= p.sum()
    nll -= math.log(p[x[t + 1]]); hit += p.argmax() == x[t + 1]
print("int8   val bpc %.3f top1 %.1f%% (50k chars)" % (nll / 50000 / math.log(2), hit / 500))
