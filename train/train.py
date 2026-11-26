"""Train the tiny character GRU. Stateful truncated BPTT: B parallel streams
through the corpus with the hidden state carried across windows, which is
exactly how the browser runs it (one endless stream of keystrokes)."""
import math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(os.cpu_count())
torch.manual_seed(0)

V, E, H = 96, 48, int(os.environ.get("H", 256))
B, T = 128, 128
STEPS = int(os.environ.get("STEPS", 12000))
LR = 3e-3


def encode(s):
    a = np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.int64)
    out = a - 31
    out[a == 10] = 0
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, E)
        self.gru = nn.GRU(E, H, batch_first=True)
        self.head = nn.Linear(H, V)
        self.h0 = nn.Parameter(torch.zeros(1, 1, H))  # learned "start of text" state

    def forward(self, x, h=None):
        if h is None:
            h = self.h0.expand(1, x.shape[0], -1).contiguous()
        y, h = self.gru(self.emb(x), h)
        return self.head(y), h


def evaluate(m, data, n=200_000):
    m.eval()
    x = torch.from_numpy(data[:n + 1])
    with torch.no_grad():
        logits, _ = m(x[:-1].unsqueeze(0))
        loss = nn.functional.cross_entropy(logits[0], x[1:])
        acc = (logits[0].argmax(-1) == x[1:]).float().mean()
    m.train()
    return loss.item() / math.log(2), acc.item()


if __name__ == "__main__":
    tr = encode(open("corpus_train.txt").read())
    va = encode(open("corpus_val.txt").read())
    L = len(tr) // B
    streams = torch.from_numpy(tr[:L * B].reshape(B, L))
    m = Model()
    if os.path.exists("model_v0.pt"):  # warm start from the first run
        print(m.load_state_dict(torch.load("model_v0.pt"), strict=False))
    print("params", sum(p.numel() for p in m.parameters()))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05)
    h, pos, t0 = None, 0, time.time()
    for step in range(1, STEPS + 1):
        if pos + T + 1 > L:
            pos, h = 0, None
        x = streams[:, pos:pos + T + 1]
        pos += T
        if h is not None:
            # sometimes start a stream fresh from the learned start state, like a new page
            reset = (torch.rand(1, B, 1) < 0.15).float()
            h = reset * m.h0.expand(1, B, -1) + (1 - reset) * h
        logits, h = m(x[:, :-1], h)
        h = h.detach()
        loss = nn.functional.cross_entropy(logits.reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item()/math.log(2):.3f} bpc  {time.time()-t0:.0f}s", flush=True)
        if step % 2000 == 0 or step == STEPS:
            bpc, acc = evaluate(m, va)
            print(f"  val {bpc:.3f} bpc  top1 {acc*100:.1f}%", flush=True)
            torch.save(m.state_dict(), "model.pt")
