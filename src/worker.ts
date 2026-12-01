import { Config, Weights, RunState, parseCheckpoint, quantizeWeights, fp32Bytes, forward, softmaxInto } from "./engine";
import { Tokenizer, Utf8Stream, tokenLabel } from "./tokenizer";
import { generate, GenOpts } from "./session";

declare const self: DedicatedWorkerGlobalScope;
const post = (m: unknown, tr?: Transferable[]) => self.postMessage(m, tr ?? []);

let cfg: Config, wt: Weights, tk: Tokenizer, st: RunState;
let cancel = false, stepMode = false, stepWaiter: (() => void) | null = null, busy = false;

const CACHE = "tiny-llm-lab-v1";
// The 60.8 MB checkpoint is served by Hugging Face (open CORS, MIT-licensed weights); override with ?model=URL.
const TOKENIZER_URL = "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin";
const MODEL_URL = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin";

async function fetchBuf(url: string, phase: string): Promise<ArrayBuffer> {
  try {
    const c = await caches.open(CACHE);
    const hit = await c.match(url);
    if (hit) { const b = await hit.arrayBuffer(); post({ type: "progress", phase, loaded: b.byteLength, total: b.byteLength, cached: true }); return b; }
  } catch { /* cache unavailable */ }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to download ${url} (HTTP ${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body!.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); loaded += value.length;
    const now = performance.now();
    if (now - last > 80) { last = now; post({ type: "progress", phase, loaded, total }); }
  }
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  post({ type: "progress", phase, loaded, total: total || loaded });
  try { const c = await caches.open(CACHE); await c.put(url, new Response(out.buffer.slice(0), { headers: { "content-type": "application/octet-stream" } })); } catch { /* ignore */ }
  return out.buffer;
}

async function load(base: string, modelOverride?: string) {
  const [model, tokb] = await Promise.all([fetchBuf(modelOverride || MODEL_URL, "model"), fetchBuf(TOKENIZER_URL, "tokenizer")]);
  const p = parseCheckpoint(model);
  cfg = p.cfg; wt = { fp: p.w };
  tk = new Tokenizer(tokb, cfg.vocabSize);
  st = new RunState(cfg);
  post({ type: "ready", cfg, fpBytes: fp32Bytes(cfg), modelBytes: model.byteLength });
}

function ensureQ8() {
  if (wt.q8) return;
  const t0 = performance.now();
  wt.q8 = quantizeWeights(cfg, wt.fp);
  post({ type: "quantized", ms: performance.now() - t0, bytes: wt.q8.bytes });
}

const yieldNow = () => new Promise<void>((r) => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });

async function runGenerate(o: { prompt: string; maxNew: number; temperature: number; topK: number; seed: number; kvCache: boolean; int8: boolean; step: boolean; runId: number }) {
  busy = true; cancel = false; stepMode = o.step;
  try {
    if (o.int8) ensureQ8();
    const ids = tk.encode(o.prompt, true, false);
    if (ids.length >= cfg.seqLen) throw new Error(`Prompt is ${ids.length} tokens; the model's context is ${cfg.seqLen}.`);
    post({ type: "start", runId: o.runId, prompt: ids.map((id) => ({ id, label: tokenLabel(tk, id) })), promptText: decodeAll(ids) });
    const u = new Utf8Stream();
    let prev = ids[ids.length - 1];
    const go: GenOpts = { promptTokens: ids, maxNew: o.maxNew, temperature: o.temperature, topK: o.topK, seed: o.seed, kvCache: o.kvCache, int8: o.int8 };
    let n = 0, totalMs = 0;
    const res = await generate(cfg, wt, st, go, async (s) => {
      n++; totalMs += s.latencyMs;
      const piece = u.push(tk.pieceBytes(prev, s.id)); prev = s.id;
      const top = s.top.map((t) => ({ id: t.id, p: t.p, label: tokenLabel(tk, t.id) }));
      post({ type: "token", runId: o.runId, id: s.id, label: tokenLabel(tk, s.id), piece, pos: s.pos, latencyMs: s.latencyMs, top, att: s.att, n, totalMs }, [s.att.buffer]);
      if (cancel) return true;
      if (stepMode) await new Promise<void>((r) => { stepWaiter = r; });
      else await yieldNow();
      return cancel;
    });
    post({ type: "done", runId: o.runId, n, totalMs, prefillMs: res.prefillMs, stopped: cancel });
  } catch (e) {
    post({ type: "error", message: (e as Error).message });
  } finally { busy = false; stepWaiter = null; }
}

function decodeAll(ids: number[]): string {
  const u = new Utf8Stream();
  let s = "", prev = 1;
  for (let i = 1; i < ids.length; i++) { s += u.push(tk.pieceBytes(prev, ids[i])); prev = ids[i]; }
  return s;
}

// ---------- benchmark ----------
async function bench(n: number, prompt: string) {
  busy = true; cancel = false;
  try {
    ensureQ8();
    const ids = tk.encode(prompt, true, false);
    const configs = [
      { int8: false, kvCache: true }, { int8: true, kvCache: true },
      { int8: false, kvCache: false }, { int8: true, kvCache: false },
    ];
    // warm up the JIT so the first row is not penalised
    await generate(cfg, wt, st, { promptTokens: ids, maxNew: 6, temperature: 0, topK: 0, seed: 1, kvCache: true, int8: false, wantAtt: false }, () => {});
    await generate(cfg, wt, st, { promptTokens: ids, maxNew: 6, temperature: 0, topK: 0, seed: 1, kvCache: true, int8: true, wantAtt: false }, () => {});
    const rows: unknown[] = [];
    let refTokens: number[] = [];
    let refLogits: Float32Array[] = [];
    const pa = new Float32Array(cfg.vocabSize), pb = new Float32Array(cfg.vocabSize);
    let drift: unknown = null;
    for (let ci = 0; ci < configs.length; ci++) {
      if (cancel) break;
      const c = configs[ci];
      post({ type: "bench-progress", index: ci, total: configs.length, label: label(c) });
      await yieldNow();
      const lat: number[] = [];
      const toks: number[] = [];
      const logits: Float32Array[] = [];
      const t0 = performance.now();
      await generate(cfg, wt, st, { promptTokens: ids, maxNew: n, temperature: 0, topK: 0, seed: 1, kvCache: c.kvCache, int8: c.int8, wantAtt: false, topN: 1 }, (s) => {
        lat.push(s.latencyMs); toks.push(s.id);
        if (c.kvCache && !c.int8 && ci === 0) logits.push(st.logits.slice());
      });
      const wall = performance.now() - t0;
      const sum = lat.reduce((a, b) => a + b, 0);
      if (ci === 0) { refTokens = toks; refLogits = logits; }
      let div = 0; while (div < Math.min(toks.length, refTokens.length) && toks[div] === refTokens[div]) div++;
      rows.push({ ...c, tokens: toks.length, tokPerSec: toks.length / (sum / 1000), msPerToken: sum / toks.length, wallMs: wall, firstDivergence: (div === refTokens.length && toks.length === refTokens.length) ? null : div, identicalToFp32: div === refTokens.length && toks.length === refTokens.length, weightBytes: c.int8 ? wt.q8!.bytes : fp32Bytes(cfg) });
      if (c.int8 && c.kvCache) {
        // teacher-forced drift: feed fp32's greedy tokens through int8 and compare logits at each step
        const s2 = new RunState(cfg);
        let agree = 0, klSum = 0, maxDiff = 0, steps = 0;
        const seq = ids.concat(refTokens);
        for (let i = 0; i < ids.length + refTokens.length - 1; i++) {
          const lg = forward(cfg, wt, s2, seq[i], i, i >= ids.length - 1, true);
          if (!lg) continue;
          const r = refLogits[i - (ids.length - 1)];
          if (!r) continue;
          steps++;
          let ai = 0, bi = 0;
          for (let k = 1; k < r.length; k++) { if (r[k] > r[ai]) ai = k; if (lg[k] > lg[bi]) bi = k; }
          if (ai === bi) agree++;
          softmaxInto(r, pa); softmaxInto(lg, pb);
          let kl = 0;
          for (let k = 0; k < pa.length; k++) if (pa[k] > 1e-12) kl += pa[k] * Math.log(pa[k] / Math.max(pb[k], 1e-12));
          klSum += kl;
          for (let k = 0; k < r.length; k++) { const d = Math.abs(r[k] - lg[k]); if (d > maxDiff) maxDiff = d; }
        }
        drift = { steps, top1Agreement: agree / steps, meanKL: klSum / steps, maxLogitDiff: maxDiff };
      }
    }
    post({ type: "bench-result", rows, drift, prompt, n });
  } catch (e) { post({ type: "error", message: (e as Error).message }); }
  finally { busy = false; }
}
const label = (c: { int8: boolean; kvCache: boolean }) => `${c.int8 ? "int8" : "fp32"}, KV cache ${c.kvCache ? "on" : "off"}`;

self.onmessage = (ev: MessageEvent) => {
  const m = ev.data;
  switch (m.type) {
    case "load": load(m.base, m.model).catch((e) => post({ type: "error", fatal: true, message: String(e.message ?? e) })); break;
    case "generate": if (!busy) runGenerate(m.opts); break;
    case "bench": if (!busy) bench(m.n, m.prompt); break;
    case "stop": cancel = true; if (stepWaiter) { const w = stepWaiter; stepWaiter = null; w(); } break;
    case "next": if (stepWaiter) { const w = stepWaiter; stepWaiter = null; w(); } break;
    case "setStep": stepMode = m.step; if (!stepMode && stepWaiter) { const w = stepWaiter; stepWaiter = null; w(); } break;
    case "encode": post({ type: "encoded", ids: tk.encode(m.text, true, false).length }); break;
  }
};
