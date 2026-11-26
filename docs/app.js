import { parseModel, Predictor } from "./engine.js";

const $ = (id) => document.getElementById(id);
const ta = $("ta"), mirror = $("mirror"), glyph = $("glyph"), glyphLabel = $("glyphLabel");
const runners = $("runners"), trail = $("trail"), hint = $("hint");
const KEY = "pretype.v1";

let P = null, ghost = "", busy = null, dirty = false, saveTimer = 0;
const lat = [];                 // recent per-keystroke compute times (ms)
const keyTimes = [];            // timestamps of recent typed characters

const NAMES = { " ": "space", "\n": "return" };
const show = (ch) => NAMES[ch] ?? ch;

function resize() {
  ta.style.height = "auto";
  ta.style.height = ta.scrollHeight + "px";
}

function paintMirror() {
  const atEnd = ta.selectionStart === ta.value.length && ta.selectionEnd === ta.value.length;
  mirror.textContent = ta.value;
  if (ghost && atEnd && document.activeElement === ta) {
    const a = document.createElement("span");
    a.className = "g first"; a.textContent = ghost[0] === "\n" ? "↵" : ghost[0];
    mirror.append(a);
    if (ghost.length > 1) {
      const b = document.createElement("span");
      b.className = "g"; b.textContent = ghost.slice(1);
      mirror.append(b);
    }
  }
}

function paintOracle() {
  if (!P) return;
  const top = P.top(5);
  const best = top[0];
  const conf = best.p;
  const isWord = best.ch in NAMES;
  glyph.textContent = show(best.ch);
  glyph.classList.toggle("word", isWord);
  // confident guesses are heavy and upright; unsure ones go light and casual
  const wght = Math.round(300 + 700 * Math.min(1, conf * 1.15));
  const casl = (1 - Math.min(1, conf * 1.2)).toFixed(2);
  glyph.style.fontVariationSettings = `"wght" ${wght}, "CASL" ${casl}`;
  glyphLabel.textContent = `${Math.round(conf * 100)}% sure`;

  runners.replaceChildren(...top.slice(1).map(({ ch, p }) => {
    const li = document.createElement("li");
    const c = document.createElement("span");
    c.className = "ch" + (ch in NAMES ? " sp" : ""); c.textContent = show(ch);
    const bar = document.createElement("span"); bar.className = "bar";
    const b = document.createElement("b"); b.style.width = Math.max(2, (p / conf) * 100) + "%"; bar.append(b);
    const pc = document.createElement("span"); pc.className = "pc"; pc.textContent = (p * 100).toFixed(p < 0.1 ? 1 : 0) + "%";
    li.append(c, bar, pc);
    return li;
  }));
}

function paintStats() {
  if (!P) return;
  const r = P.recent, st = P.stats;
  $("sRecent").textContent = r.length ? Math.round((r.reduce((a, b) => a + b, 0) / r.length) * 100) + "%" : "–";
  $("sAll").textContent = st.typed ? `${Math.round((st.hits / st.typed) * 100)}%` : "–";
  const now = performance.now();
  while (keyTimes.length && now - keyTimes[0] > 12000) keyTimes.shift();
  if (keyTimes.length > 8) {
    const span = Math.max(3000, now - keyTimes[0]);
    $("sWpm").textContent = Math.round((keyTimes.length / 5) / (span / 60000)) + " wpm";
  }
  if (lat.length) $("sLat").textContent = (lat.reduce((a, b) => a + b, 0) / lat.length).toFixed(2) + " ms";
  $("sLearn").textContent = st.learnedChars.toLocaleString() + " letters";

  const w = trail.clientWidth || 600, n = Math.min(r.length, Math.floor(w / 5));
  const frag = document.createDocumentFragment();
  for (const hit of r.slice(r.length - n)) { const i = document.createElement("i"); if (!hit) i.className = "m"; frag.append(i); }
  trail.replaceChildren(frag);
}

function frame() {
  if (!dirty) return;
  dirty = false;
  if (P && !busy) {
    const atEnd = ta.selectionStart === ta.value.length;
    ghost = atEnd ? P.ghost() : "";
    paintOracle();
    paintStats();
  }
  paintMirror();
}
const request = () => { if (!dirty) { dirty = true; requestAnimationFrame(frame); } };

// long text (pastes, files) is processed a slice per frame so typing never stalls
function pump(text, onDone) {
  busy = { text, onDone };
  const step = () => {
    if (!busy) return;
    const done = P.sync(busy.text, { budget: 10 });
    if (!done) {
      glyphLabel.textContent = `reading ${Math.round((P.text.length / busy.text.length) * 100)}%`;
      requestAnimationFrame(step);
      return;
    }
    const cb = busy.onDone; busy = null;
    cb && cb();
    request();
  };
  step();
}

function onInput(e) {
  resize();
  if (!P) return request();
  const text = ta.value;
  const grow = text.length - P.text.length;
  if (busy) { busy.text = text; return; }
  if (grow > 200) return pump(text, scheduleSave);
  const typed = ["insertText", "insertLineBreak", "insertCompositionText"].includes(e?.inputType);
  const t0 = performance.now();
  P.sync(text, { typed });
  lat.push(performance.now() - t0); if (lat.length > 50) lat.shift();
  if (typed && grow === 1) keyTimes.push(performance.now());
  scheduleSave();
  request();
}

function scheduleSave() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 1500);
}
function save() {
  if (!P) return;
  try {
    localStorage.setItem(KEY, JSON.stringify({ ...P.exportState(), draft: ta.value.slice(-20000) }));
  } catch { /* storage full or disabled: keep working, just don't remember */ }
}

ta.addEventListener("input", onInput);
ta.addEventListener("keydown", (e) => {
  if (e.key === "Tab" && !e.shiftKey && ghost && ta.selectionStart === ta.value.length) {
    e.preventDefault();
    ta.setRangeText(ghost, ta.value.length, ta.value.length, "end");
    onInput({ inputType: "insertFromGhost" });
  }
});
for (const ev of ["select", "click", "focus", "blur", "keyup"]) ta.addEventListener(ev, request);
window.addEventListener("resize", () => { resize(); request(); });
window.addEventListener("pagehide", save);
document.addEventListener("visibilitychange", () => document.hidden && save());

$("teach").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f || !P) return;
  const text = (await f.text()).slice(0, 150000);
  e.target.value = "";
  ta.disabled = true;
  P.reset();
  pump(text, () => {
    P.reset();
    P.sync(ta.value);
    ta.disabled = false; ta.focus();
    hint.textContent = `Learned from ${f.name}: ${text.length.toLocaleString()} characters.`;
    save();
  });
});
$("forget").addEventListener("click", () => {
  if (!P || !confirm("Forget everything pretype has learned about your typing, and clear the text?")) return;
  P.forget();
  localStorage.removeItem(KEY);
  ta.value = ""; resize();
  lat.length = 0; keyTimes.length = 0;
  ["sWpm", "sLat"].forEach((id) => ($(id).textContent = "–"));
  ta.focus();
  request();
});

async function boot() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(KEY) || "null"); } catch {}
  if (saved?.draft && !ta.value) { ta.value = saved.draft; resize(); }
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
  const buf = await (await fetch("model.bin")).arrayBuffer();
  P = new Predictor(parseModel(buf));
  if (saved) P.importState(saved);
  if (ta.value) pump(ta.value); else request();
}
boot().catch((err) => {
  glyphLabel.textContent = "The model didn't load. Reload the page to try again.";
  console.error(err);
});
