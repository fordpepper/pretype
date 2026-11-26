// pretype engine: a tiny character GRU (pretrained, int8) mixed with an
// adaptive n-gram model of *your* typing. Everything learns online:
//   - n-gram counts (orders 1..8) over what you type
//   - a geometric mixer that learns how much to trust each model, per context
//   - the GRU's output layer, nudged by SGD towards your text
// Plain ES module, no dependencies; runs in browsers and in Node for tests.

export const V = 96;
const ORDERS = [1, 2, 3, 4, 6, 8];
const NM = ORDERS.length + 1;          // mixer inputs: gru + each n-gram order
const NSETS = ORDERS.length + 1;       // mixer weight set = how many orders have seen this context
const CBITS = 20, TBITS = 18;          // hashed table sizes per order
const BETA = 0.6;                      // prior strength of the GRU inside each n-gram estimate
const LAG = 3;                         // learn a character only once you've typed 3 past it (typos get fixed first)
const KEEP = 400;                      // positions kept for instant backspace
const LOGMIN = -14;

const SUBS = { "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " ", "\t": " " };
export function code(ch) {
  if (ch === "\n") return 0;
  const c = ch.charCodeAt(0);
  if (c >= 32 && c < 127) return c - 31;
  const s = SUBS[ch];
  if (s) return s.charCodeAt(0) - 31;
  const n = ch.normalize("NFKD").charCodeAt(0);
  return n >= 32 && n < 127 ? n - 31 : 1;
}
export const char = (i) => (i === 0 ? "\n" : String.fromCharCode(i + 31));

export function parseModel(buf) {
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const base = 4 + hl, m = { V: head.V, H: head.H };
  for (const s of head.sections) {
    const o = base + s.offset;
    if (s.kind === "f32") { m[s.name] = new Float32Array(buf.slice(o, o + s.rows * 4)); continue; }
    const sc = new Float32Array(buf.slice(o, o + s.rows * 4));
    const q = new Int8Array(buf, o + s.rows * 4, s.rows * s.cols);
    const a = new Float32Array(s.rows * s.cols);
    for (let r = 0; r < s.rows; r++) for (let c = 0; c < s.cols; c++) a[r * s.cols + c] = q[r * s.cols + c] * sc[r];
    m[s.name] = a;
  }
  return m;
}

const sig = (x) => 1 / (1 + Math.exp(-x));

export class Predictor {
  constructor(model) {
    this.m = model;
    const H = (this.H = model.H);
    this.wo0 = model.wo; this.bo0 = model.bo;          // pretrained head (kept for reset / diff)
    this.wo = model.wo.slice(); this.bo = model.bo.slice();
    this.gh = new Float32Array(3 * H);
    this.counts = ORDERS.map(() => new Uint16Array(1 << CBITS));
    this.totals = ORDERS.map(() => new Uint16Array(1 << TBITS));
    this.w = new Float32Array(NSETS * NM);
    for (let s = 0; s < NSETS; s++) this.w[s * NM] = 1;  // start as pure GRU
    this.lrMix = 0.004; this.lrHead = 0.003;
    this.learned = "";       // committed text (persisted, used to rebuild counts)
    this.stats = { typed: 0, hits: 0, top3: 0, bits: 0, learnedChars: 0 };
    this.recent = [];        // last keystrokes: 1 hit, 0 miss
    this.reset();
  }

  reset() {
    this.text = "";
    this.codes = [];
    this.entries = [];       // entries[i - this.base] = prediction for position i
    this.base = 0;
    this.committed = 0;
    this.entries.push(this._predict(this._h0(), new Uint8Array(8).fill(255)));
  }

  _h0() { return this.m.h0 ? this.m.h0.slice() : new Float32Array(this.H); }

  // --- core math -----------------------------------------------------------
  _gru(h, c, out) {
    const H = this.H, m = this.m, W = m.whh, b = m.bhh, gh = this.gh, gi = m.gi, g0 = c * 3 * H;
    for (let j = 0; j < 3 * H; j++) {
      let s = b[j];
      const r = j * H;
      for (let k = 0; k < H; k++) s += W[r + k] * h[k];
      gh[j] = s;
    }
    for (let k = 0; k < H; k++) {
      const r = sig(gi[g0 + k] + gh[k]);
      const z = sig(gi[g0 + H + k] + gh[H + k]);
      const n = Math.tanh(gi[g0 + 2 * H + k] + r * gh[2 * H + k]);
      out[k] = (1 - z) * n + z * h[k];
    }
    return out;
  }

  static _hash(ctx, k) {          // ctx[0] = most recent char
    let h = 0x811c9dc5 ^ (k * 0x2545f491);
    for (let i = 0; i < k; i++) {
      if (ctx[i] === 255) return -1;
      h = Math.imul(h ^ ctx[i], 0x01000193);
    }
    return h >>> 0;
  }
  static _slot(h, c) { return Math.imul(h ^ Math.imul(c + 1, 0x9e3779b1), 0x85ebca6b) >>> (32 - CBITS); }

  // prediction for the next char given state h and recent context
  _predict(h, ctx) {
    const H = this.H, wo = this.wo, bo = this.bo;
    const pg = new Float32Array(V), xs = new Float32Array(NM * V), P = new Float32Array(V);
    let mx = -1e9;
    for (let v = 0; v < V; v++) {
      let s = bo[v]; const r = v * H;
      for (let k = 0; k < H; k++) s += wo[r + k] * h[k];
      pg[v] = s; if (s > mx) mx = s;
    }
    let z = 0;
    for (let v = 0; v < V; v++) { pg[v] = Math.exp(pg[v] - mx); z += pg[v]; }
    for (let v = 0; v < V; v++) { pg[v] /= z; xs[v] = Math.max(LOGMIN, Math.log(pg[v])); }
    const hashes = new Int32Array(ORDERS.length).fill(-1);
    let seen = 0;
    for (let o = 0; o < ORDERS.length; o++) {
      const hc = Predictor._hash(ctx, ORDERS[o]);
      const off = (o + 1) * V;
      if (hc < 0) { for (let v = 0; v < V; v++) xs[off + v] = xs[v]; continue; }
      hashes[o] = hc | 0;
      const N = this.totals[o][hc >>> (32 - TBITS)];
      if (N > 0) seen++;
      const cnt = this.counts[o], d = 1 / (N + BETA);
      for (let v = 0; v < V; v++) {
        const n = N > 0 ? cnt[Predictor._slot(hc, v)] : 0;
        xs[off + v] = Math.max(LOGMIN, Math.log((n + BETA * pg[v]) * d));
      }
    }
    const set = seen, w = this.w, wb = set * NM;
    mx = -1e9;
    for (let v = 0; v < V; v++) {
      let s = 0;
      for (let j = 0; j < NM; j++) s += w[wb + j] * xs[j * V + v];
      P[v] = s; if (s > mx) mx = s;
    }
    z = 0;
    for (let v = 0; v < V; v++) { P[v] = Math.exp(P[v] - mx); z += P[v]; }
    let best = 0;
    for (let v = 0; v < V; v++) { P[v] /= z; if (P[v] > P[best]) best = v; }
    return { h, ctx, pg, xs, P, set, hashes, best };
  }

  _learn(e, y) {
    // mixer: gradient of -log P(y) w.r.t. the active weight set
    const w = this.w, wb = e.set * NM, xs = e.xs, P = e.P;
    for (let j = 0; j < NM; j++) {
      let ex = 0;
      for (let v = 0; v < V; v++) ex += P[v] * xs[j * V + v];
      w[wb + j] -= this.lrMix * (ex - xs[j * V + y]);
    }
    // GRU output layer: softmax regression step on the user's character
    const H = this.H, h = e.h, wo = this.wo, bo = this.bo, pg = e.pg;
    for (let v = 0; v < V; v++) {
      const g = (pg[v] - (v === y ? 1 : 0)) * this.lrHead;
      if (Math.abs(g) < 1e-6) continue;
      bo[v] -= g; const r = v * H;
      for (let k = 0; k < H; k++) wo[r + k] -= g * h[k];
    }
    this._count(e.hashes, y);
  }

  _count(hashes, y) {
    for (let o = 0; o < ORDERS.length; o++) {
      const hc = hashes[o];
      if (hc === -1) continue;
      const cnt = this.counts[o], tot = this.totals[o], s = Predictor._slot(hc >>> 0, y), t = (hc >>> 0) >>> (32 - TBITS);
      if (tot[t] >= 65000) continue;
      if (cnt[s] < 65535) cnt[s]++;
      tot[t]++;
    }
  }

  // --- streaming text API --------------------------------------------------
  get current() { return this.entries[this.entries.length - 1]; }

  _push(c, typed) {
    const e = this.current;
    if (typed) {
      const hit = e.best === c ? 1 : 0;
      let rank = 0; for (let v = 0; v < V; v++) if (e.P[v] > e.P[c]) rank++;
      this.stats.typed++; this.stats.hits += hit; this.stats.top3 += rank < 3 ? 1 : 0;
      this.stats.bits += -Math.log2(Math.max(e.P[c], 1e-9));
      this.recent.push(hit); if (this.recent.length > 400) this.recent.shift();
    }
    const h = this._gru(e.h, c, new Float32Array(this.H));
    const ctx = new Uint8Array(8); ctx[0] = c; ctx.set(e.ctx.subarray(0, 7), 1);
    this.codes.push(c);
    this.entries.push(this._predict(h, ctx));
  }

  _commit() {
    const end = this.codes.length - LAG;
    while (this.committed < end) {
      const i = this.committed, e = this.entries[i - this.base], c = this.codes[i];
      this._learn(e, c);
      this.learned += char(c);
      this.stats.learnedChars++;
      this.committed++;
    }
    if (this.learned.length > 120000) this.learned = this.learned.slice(-100000);
    // drop old states we no longer need for backspace
    const drop = Math.min(this.committed, this.codes.length - KEEP) - this.base;
    if (drop > 0) { this.entries.splice(0, drop); this.base += drop; }
  }

  // Bring the model in line with the full text. Returns true if done; with a
  // budget (ms) long pastes are processed incrementally across calls.
  sync(text, { typed = false, budget = Infinity } = {}) {
    const t0 = performance.now();
    const old = this.text;
    let p = 0;
    const lim = Math.min(old.length, text.length);
    while (p < lim && old.charCodeAt(p) === text.charCodeAt(p)) p++;
    if (p < this.codes.length) this._rewind(p);
    let i = this.codes.length;
    const single = typed && text.length - i === 1;
    while (i < text.length) {
      this._push(code(text[i]), single);
      i++;
      this.text = text.slice(0, i);
      if ((i & 31) === 0) this._commit();
      if (performance.now() - t0 > budget) { this._commit(); return false; }
    }
    this.text = text;
    this._commit();
    return true;
  }

  _rewind(p) {
    if (p >= this.base) {
      this.entries.length = p - this.base + 1;
      this.codes.length = p;
      this.committed = Math.min(this.committed, p);
      this.text = this.text.slice(0, p);
      return;
    }
    // deleted further back than we keep states for: warm up again on the tail
    const keep = this.text.slice(0, p), committed = this.committed;
    this.reset();
    const from = Math.max(0, p - 600);
    for (let i = 0; i < from; i++) this.codes.push(code(keep[i]));
    this.base = from;
    const ctx = new Uint8Array(8).fill(255);
    for (let i = 0; i < 8 && from - 1 - i >= 0; i++) ctx[i] = this.codes[from - 1 - i];
    this.entries = [this._predict(this._h0(), ctx)];
    for (let i = from; i < p; i++) this._push(code(keep[i]), false);
    this.text = keep;
    this.committed = Math.max(p, Math.min(committed, p));
  }

  top(k = 5, e = this.current) {
    const idx = [...e.P.keys()].sort((a, b) => e.P[b] - e.P[a]).slice(0, k);
    return idx.map((v) => ({ ch: char(v), p: e.P[v] }));
  }

  // greedy look-ahead to the end of the word, as long as it stays likely
  ghost(maxLen = 14, minP = 0.28) {
    let e = this.current, out = "", pr = 1;
    for (let i = 0; i < maxLen; i++) {
      const c = e.best, p = e.P[c];
      if (pr * p < minP) break;
      if ((c === 1 || c === 0) && i > 0) break;
      pr *= p; out += char(c);
      if (c === 1 || c === 0 || ".,!?;:".includes(char(c))) break;
      const h = this._gru(e.h, c, new Float32Array(this.H));
      const ctx = new Uint8Array(8); ctx[0] = c; ctx.set(e.ctx.subarray(0, 7), 1);
      e = this._predict(h, ctx);
    }
    return out;
  }

  // --- persistence ---------------------------------------------------------
  exportState() {
    const dwo = new Float32Array(this.wo.length), dbo = new Float32Array(V);
    for (let i = 0; i < dwo.length; i++) dwo[i] = this.wo[i] - this.wo0[i];
    for (let i = 0; i < V; i++) dbo[i] = this.bo[i] - this.bo0[i];
    return { v: 1, learned: this.learned, w: Array.from(this.w), stats: this.stats, dwo: b64(dwo), dbo: b64(dbo) };
  }

  importState(s) {
    if (!s || s.v !== 1) return;
    this.w.set(s.w);
    this.stats = s.stats;
    const dwo = unb64(s.dwo), dbo = unb64(s.dbo);
    for (let i = 0; i < dwo.length; i++) this.wo[i] = this.wo0[i] + dwo[i];
    for (let i = 0; i < V; i++) this.bo[i] = this.bo0[i] + dbo[i];
    this.learned = s.learned || "";
    // rebuild n-gram counts from the remembered text
    const ctx = new Uint8Array(8).fill(255), hashes = new Int32Array(ORDERS.length);
    for (const ch of this.learned) {
      const c = code(ch);
      for (let o = 0; o < ORDERS.length; o++) { const h = Predictor._hash(ctx, ORDERS[o]); hashes[o] = h < 0 ? -1 : h | 0; }
      this._count(hashes, c);
      ctx.copyWithin(1, 0, 7); ctx[0] = c;
    }
    this.reset();
  }

  forget() {
    this.wo.set(this.wo0); this.bo.set(this.bo0);
    this.counts.forEach((a) => a.fill(0)); this.totals.forEach((a) => a.fill(0));
    this.w.fill(0); for (let s = 0; s < NSETS; s++) this.w[s * NM] = 1;
    this.learned = ""; this.recent = [];
    this.stats = { typed: 0, hits: 0, top3: 0, bits: 0, learnedChars: 0 };
    this.reset();
  }
}

function b64(f32) {
  const u = new Uint8Array(f32.buffer); let s = "";
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
  return btoa(s);
}
function unb64(s) {
  const b = atob(s), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  return new Float32Array(u.buffer);
}
