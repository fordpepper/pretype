// Simulate someone typing, keystroke by keystroke, through the real engine.
// usage: node test/sim.mjs <file> [passes]
import { readFileSync } from "node:fs";
import { parseModel, Predictor } from "../docs/engine.js";

const buf = readFileSync(new URL("../docs/model.bin", import.meta.url));
const m = parseModel(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const p = new Predictor(m);
const text = readFileSync(process.argv[2], "utf8").slice(0, +(process.env.N || 20000));
const passes = +(process.argv[3] || 2);

for (let pass = 0; pass < passes; pass++) {
  p.reset();
  let s = "", hits = 0, n = 0, worst = 0, tot = 0, ghostT = 0, ghostSaved = 0;
  const seg = [];
  for (let i = 0; i < text.length; i++) {
    const want = p.current.best;
    s += text[i];
    const t0 = performance.now();
    p.sync(s, { typed: true });
    const dt = performance.now() - t0;
    if (i % 10 === 0) { const g0 = performance.now(); p.ghost(); ghostT = Math.max(ghostT, performance.now() - g0); }
    tot += dt; worst = Math.max(worst, dt);
    const ok = p.recent[p.recent.length - 1];
    hits += ok; n++;
    if (n % 2000 === 0) { seg.push((hits / 2000 * 100).toFixed(1)); hits = 0; }
    // occasional typo + backspace, like a real person
    if (i % 97 === 50) { p.sync(s + "q", { typed: true }); p.sync(s, { typed: true }); }
  }
  console.log(`pass ${pass + 1}: top1 per 2k chars [${seg.join(" ")}]  avg ${(tot / n).toFixed(3)}ms  worst ${worst.toFixed(2)}ms  ghost worst ${ghostT.toFixed(2)}ms`);
}
const st = p.stats;
console.log(`lifetime top1 ${(st.hits / st.typed * 100).toFixed(1)}% top3 ${(st.top3 / st.typed * 100).toFixed(1)}% bpc ${(st.bits / st.typed).toFixed(3)}`);
console.log("mixer weights (set 0 and 6):", Array.from(p.w.slice(0, 7)).map(x => x.toFixed(2)).join(" "), "|", Array.from(p.w.slice(42, 49)).map(x => x.toFixed(2)).join(" "));
const saved = JSON.stringify(p.exportState());
console.log("saved state size", (saved.length / 1024).toFixed(0), "KB");
const q = new Predictor(m); q.importState(JSON.parse(saved));
let s = "", h = 0; const probe = text.slice(0, 3000);
for (const ch of probe) { const b = q.current.best; s += ch; q.sync(s, { typed: true }); h += q.recent.at(-1); }
console.log(`restored model on first 3k chars: ${(h / probe.length * 100).toFixed(1)}%`);
