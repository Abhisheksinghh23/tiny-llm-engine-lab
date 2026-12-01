const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
interface Cand { id: number; p: number; label: string }
interface TokMsg { runId: number; id: number; label: string; piece: string; pos: number; latencyMs: number; top: Cand[]; att: Float32Array; n: number; totalMs: number }

const worker = new Worker("worker.js");
let cfg: { nLayers: number; nHeads: number; seqLen: number; vocabSize: number } | null = null;
let fpBytes = 0, q8Bytes = 0;
let running = false, runId = 0, runCounter = 0;
let ctxLabels: string[] = [];
let lat: number[] = [];
let latestTok: TokMsg | null = null;
let sel = { l: 0, h: 0 };
let curRun: { int8: boolean; kv: boolean; temp: number; topK: number } | null = null;
let outEl = $("output");
let genSpan: HTMLElement | null = null;

const PRESETS = ["Once upon a time", "One day, a little dog named Max", "Lily and Tom went to the park", "The big red ball", "Tim was sad because"];
for (const p of PRESETS) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = p;
  b.onclick = () => { ($("prompt") as HTMLTextAreaElement).value = p; };
  $("presets").appendChild(b);
}

// ---------- loading ----------
const base = "";
worker.postMessage({ type: "load", base, model: new URLSearchParams(location.search).get("model") || undefined });
const fmtMB = (b: number) => (b / 1e6).toFixed(1) + " MB";

worker.onmessage = (ev: MessageEvent) => {
  const m = ev.data;
  switch (m.type) {
    case "progress": {
      const pct = m.total ? (m.loaded / m.total) * 100 : 0;
      ($("loadbar") as HTMLElement).style.width = pct + "%";
      $("loadmsg").textContent = m.cached ? `Loaded ${m.phase} from cache` : `Downloading ${m.phase}: ${fmtMB(m.loaded)}${m.total ? " of " + fmtMB(m.total) : ""}`;
      break;
    }
    case "ready":
      cfg = m.cfg; fpBytes = m.fpBytes;
      $("loader").hidden = true; $("app").hidden = false;
      $("s-cfg").textContent = "fp32";
      buildAttGrid();
      break;
    case "quantized": q8Bytes = m.bytes; break;
    case "start": onStart(m); break;
    case "token": onToken(m); break;
    case "done": onDone(m); break;
    case "error":
      if (m.fatal) { const e = $("loaderr"); e.hidden = false; e.textContent = m.message; $("loadmsg").textContent = "Could not load the model."; }
      else { showErr(m.message); setRunning(false); $("benchgo").removeAttribute("disabled"); }
      break;
    case "bench-progress": $("benchmsg").textContent = `Running ${m.index + 1} of ${m.total}: ${m.label}...`; break;
    case "bench-result": onBench(m); break;
  }
};
worker.onerror = (e) => { const el = $("loaderr"); el.hidden = false; el.textContent = "Worker error: " + e.message; };

function showErr(msg: string) { const e = $("err"); e.hidden = !msg; e.textContent = msg; }

// ---------- controls ----------
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const el = (id: string) => $(id) as any;
function syncLabels() {
  $("tempv").textContent = Number(el("temp").value).toFixed(2).replace(/0$/, "");
  const t = Number(el("temp").value);
  $("tempv").textContent = t === 0 ? "0 (greedy)" : t.toFixed(2);
  const k = Number(el("topk").value);
  $("topkv").textContent = k === 0 ? "off" : String(k);
  $("nocachewarn").hidden = el("kv").checked;
}
["temp", "topk", "kv"].forEach((id) => el(id).addEventListener("input", syncLabels));
syncLabels();
el("rnd").onclick = () => { el("seed").value = String(Math.floor(Math.random() * 1e6)); };
el("step").addEventListener("change", () => worker.postMessage({ type: "setStep", step: el("step").checked }));

function setRunning(r: boolean) {
  running = r;
  el("go").disabled = r;
  el("stop").disabled = !r;
  el("nextbtn").disabled = !(r && el("step").checked);
  el("benchgo").disabled = r;
}
el("step").addEventListener("change", () => setRunning(running));

el("go").onclick = () => {
  if (running || !cfg) return;
  showErr("");
  const maxNew = Math.max(1, Math.min(255, Number(el("maxnew").value) || 120));
  const o = {
    prompt: el("prompt").value, maxNew,
    temperature: Number(el("temp").value), topK: Number(el("topk").value), seed: Number(el("seed").value) || 1,
    kvCache: el("kv").checked, int8: el("int8").checked, step: el("step").checked, runId: ++runId,
  };
  curRun = { int8: o.int8, kv: o.kvCache, temp: o.temperature, topK: o.topK };
  setRunning(true);
  worker.postMessage({ type: "generate", opts: o });
};
el("stop").onclick = () => worker.postMessage({ type: "stop" });
el("nextbtn").onclick = () => worker.postMessage({ type: "next" });

// ---------- run events ----------
function onStart(m: { runId: number; prompt: { id: number; label: string }[]; promptText: string }) {
  ctxLabels = m.prompt.map((p) => p.label);
  lat = []; latestTok = null;
  outEl.textContent = "";
  const ps = document.createElement("span"); ps.className = "prompt"; ps.textContent = m.promptText;
  genSpan = document.createElement("span");
  outEl.append(ps, genSpan);
  $("s-tps").textContent = "-"; $("s-last").textContent = "-"; $("s-avg").textContent = "-"; $("s-n").textContent = "0";
  $("s-cfg").textContent = curRun!.int8 ? "int8" : "fp32";
  drawLat();
}

let raf = 0;
function onToken(m: TokMsg) {
  if (m.runId !== runId) return;
  ctxLabels.push(m.label);
  lat.push(m.latencyMs);
  latestTok = m;
  genSpan!.textContent += m.piece;
  outEl.scrollTop = outEl.scrollHeight;
  $("s-n").textContent = String(m.n);
  $("s-last").textContent = m.latencyMs.toFixed(1);
  $("s-avg").textContent = (m.totalMs / m.n).toFixed(1);
  $("s-tps").textContent = (m.n / (m.totalMs / 1000)).toFixed(1);
  if (!raf) raf = requestAnimationFrame(() => { raf = 0; render(); });
}

function render() {
  if (!latestTok) return;
  drawLat(); drawProbs(latestTok); drawAtt(latestTok);
}

function onDone(m: { runId: number; n: number; totalMs: number; prefillMs: number; stopped: boolean }) {
  setRunning(false);
  render();
  if (m.n > 0 && curRun) addHistory(m.n, m.totalMs, m.prefillMs);
}

// ---------- latency chart ----------
function drawLat() {
  const c = $("lat") as HTMLCanvasElement;
  const g = c.getContext("2d")!;
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  if (!lat.length) return;
  const mx = Math.max(...lat, 1);
  const bw = Math.max(1, Math.min(8, (W - 40) / lat.length));
  g.fillStyle = "#8da0b5"; g.font = "11px system-ui";
  g.fillText(mx.toFixed(0) + " ms", 4, 12);
  for (let i = 0; i < lat.length; i++) {
    const h = (lat[i] / mx) * (H - 24);
    g.fillStyle = i === lat.length - 1 ? "#f72585" : "#4cc9f0";
    g.fillRect(40 + i * bw, H - h - 4, Math.max(1, bw - 1), h);
  }
}

// ---------- probabilities ----------
function drawProbs(m: TokMsg) {
  const box = $("probbars");
  box.textContent = "";
  const T = curRun && curRun.temp > 0 ? curRun.temp : 1;
  $("probhint").textContent = `Top ${m.top.length} candidates for token ${m.n} (distribution at temperature ${T === 1 && curRun && curRun.temp === 0 ? "1, raw model output" : T}). The highlighted row is the token picked.`;
  const mx = m.top[0]?.p || 1;
  for (const c of m.top) {
    const row = document.createElement("div");
    row.className = "pbar" + (c.id === m.id ? " chosen" : "");
    row.innerHTML = '<div class="lab"></div><div class="track"><div class="fill"></div></div><div class="pct"></div>';
    (row.children[0] as HTMLElement).textContent = c.label;
    ((row.children[1] as HTMLElement).firstChild as HTMLElement).style.width = (c.p / mx) * 100 + "%";
    (row.children[2] as HTMLElement).textContent = (c.p * 100).toFixed(c.p < 0.001 ? 3 : 1) + "%";
    box.appendChild(row);
  }
}

// ---------- attention ----------
const cells: HTMLCanvasElement[][] = [];
function buildAttGrid() {
  const grid = $("attgrid");
  grid.textContent = "";
  grid.appendChild(document.createElement("span"));
  for (let h = 0; h < cfg!.nHeads; h++) { const s = document.createElement("span"); s.className = "hd"; s.textContent = "H" + (h + 1); grid.appendChild(s); }
  for (let l = 0; l < cfg!.nLayers; l++) {
    cells[l] = [];
    const s = document.createElement("span"); s.textContent = "L" + (l + 1); grid.appendChild(s);
    for (let h = 0; h < cfg!.nHeads; h++) {
      const c = document.createElement("canvas"); c.width = 140; c.height = 52;
      c.title = `Layer ${l + 1}, head ${h + 1}`;
      c.onclick = () => { sel = { l, h }; if (latestTok) drawAtt(latestTok); markSel(); };
      grid.appendChild(c); cells[l][h] = c;
    }
  }
  markSel();
}
function markSel() { cells.forEach((r, l) => r.forEach((c, h) => c.classList.toggle("sel", l === sel.l && h === sel.h))); }

function drawAtt(m: TokMsg) {
  const len = m.pos + 1, H = cfg!.nHeads;
  for (let l = 0; l < cfg!.nLayers; l++) for (let h = 0; h < H; h++) {
    const c = cells[l][h], g = c.getContext("2d")!;
    g.clearRect(0, 0, c.width, c.height);
    const off = (l * H + h) * len;
    const bw = c.width / len;
    let mx = 0;
    for (let t = 0; t < len; t++) if (m.att[off + t] > mx) mx = m.att[off + t];
    for (let t = 0; t < len; t++) {
      const v = m.att[off + t] / (mx || 1);
      g.fillStyle = `rgba(76,201,240,${Math.min(1, v).toFixed(3)})`;
      g.fillRect(t * bw, 0, Math.ceil(bw), c.height);
    }
  }
  const off = (sel.l * H + sel.h) * len;
  let mx = 0, mi = 0;
  for (let t = 0; t < len; t++) if (m.att[off + t] > mx) { mx = m.att[off + t]; mi = t; }
  $("attlabel").textContent = `Layer ${sel.l + 1}, head ${sel.h + 1}: the token "${ctxLabels[m.pos]}" (outlined) attends most to "${ctxLabels[mi]}" (${(mx * 100).toFixed(0)}%). Shading is relative to the strongest weight.`;
  const chips = $("chips");
  chips.textContent = "";
  const frag = document.createDocumentFragment();
  for (let t = 0; t < len; t++) {
    const s = document.createElement("span");
    s.className = "chip" + (t === m.pos ? " q" : "");
    s.textContent = ctxLabels[t];
    const v = m.att[off + t] / (mx || 1);
    s.style.background = `rgba(76,201,240,${(v * 0.85).toFixed(3)})`;
    s.style.color = v > 0.55 ? "#04202a" : "";
    s.title = `${(m.att[off + t] * 100).toFixed(1)}%`;
    frag.appendChild(s);
  }
  chips.appendChild(frag);
}

// ---------- history ----------
function addHistory(n: number, totalMs: number, prefillMs: number) {
  const tb = document.querySelector("#hist tbody")!;
  const r = curRun!;
  const tr = document.createElement("tr");
  const cells = [String(++runCounter), r.int8 ? "int8" : "fp32", r.kv ? "on" : "off", r.temp === 0 ? "greedy" : r.temp.toFixed(2) + (r.topK ? ` / top-${r.topK}` : ""), String(n), (n / (totalMs / 1000)).toFixed(1), (totalMs / n).toFixed(1), r.kv ? prefillMs.toFixed(0) : "n/a"];
  for (const c of cells) { const td = document.createElement("td"); td.textContent = c; tr.appendChild(td); }
  tb.prepend(tr);
  while (tb.children.length > 15) tb.lastChild!.remove();
}

// ---------- benchmark ----------
el("benchgo").onclick = () => {
  if (running) return;
  setRunning(true);
  ($("benchtab") as HTMLElement).hidden = true; $("drift").hidden = true;
  $("benchmsg").textContent = "Starting...";
  worker.postMessage({ type: "bench", n: 32, prompt: "Once upon a time" });
};
interface Row { int8: boolean; kvCache: boolean; tokens: number; tokPerSec: number; msPerToken: number; weightBytes: number; identicalToFp32: boolean; firstDivergence: number | null }
function onBench(m: { rows: Row[]; drift: { steps: number; top1Agreement: number; meanKL: number; maxLogitDiff: number } | null; n: number }) {
  setRunning(false);
  $("benchmsg").textContent = `Done. ${m.n} greedy tokens per setting.`;
  const tb = document.querySelector("#benchtab tbody")!;
  tb.textContent = "";
  for (const r of m.rows) {
    const tr = document.createElement("tr");
    const isRef = !r.int8 && r.kvCache;
    const same = isRef ? "reference" : r.identicalToFp32 ? "yes, identical" : `no, differs from token ${(r.firstDivergence ?? 0) + 1}`;
    const vals = [r.int8 ? "int8" : "fp32", r.kvCache ? "on" : "off", r.tokPerSec.toFixed(1), r.msPerToken.toFixed(1), fmtMB(r.weightBytes), same];
    for (const v of vals) { const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); }
    tb.appendChild(tr);
  }
  ($("benchtab") as HTMLElement).hidden = false;
  if (m.drift) {
    const d = $("drift"); d.hidden = false;
    const base = m.rows[0], q = m.rows[1];
    d.innerHTML = "";
    const p = document.createElement("div");
    p.innerHTML = `<b>int8 vs fp32</b> over ${m.drift.steps} teacher-forced steps (int8 reads the same tokens fp32 chose): top-1 agreement <b>${(m.drift.top1Agreement * 100).toFixed(1)}%</b>, mean KL divergence <b>${m.drift.meanKL.toFixed(4)}</b> nats, largest logit difference <b>${m.drift.maxLogitDiff.toFixed(2)}</b>. Size: ${fmtMB(base.weightBytes)} to ${fmtMB(q.weightBytes)} (${(base.weightBytes / q.weightBytes).toFixed(1)}x smaller). Speed with the cache on: ${(q.tokPerSec / base.tokPerSec).toFixed(2)}x of fp32 on this device.`;
    d.appendChild(p);
  }
  }
