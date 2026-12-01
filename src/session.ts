// Generation session shared by the worker and the Node tests.
import { Config, Weights, RunState, forward, sample, Rng, softmaxInto, topIndices } from "./engine";

export interface StepInfo {
  id: number; pos: number; latencyMs: number;
  top: { id: number; p: number }[];
  att: Float32Array; // [layer][head][pos], copy, length nLayers*nHeads*(pos+1)
  contextLen: number;
}

export interface GenOpts {
  promptTokens: number[]; maxNew: number; temperature: number; topK: number; seed: number;
  kvCache: boolean; int8: boolean; wantAtt?: boolean; topN?: number;
}

/** Runs generation, calling onStep for every generated token. onStep may be async (step mode, yielding). */
export async function generate(cfg: Config, wt: Weights, st: RunState, o: GenOpts,
  onStep: (s: StepInfo) => Promise<boolean | void> | boolean | void): Promise<{ tokens: number[]; prefillMs: number }> {
  const toks = o.promptTokens.slice();
  const rng = new Rng(o.seed);
  const probBuf = new Float32Array(cfg.vocabSize);
  const limit = Math.min(cfg.seqLen, toks.length + o.maxNew);
  let prefillMs = 0;
  let nextPos = 0; // number of positions already cached
  if (o.kvCache) {
    const t0 = performance.now();
    for (; nextPos < toks.length - 1; nextPos++) forward(cfg, wt, st, toks[nextPos], nextPos, false, o.int8);
    prefillMs = performance.now() - t0;
  }
  const out: number[] = [];
  while (toks.length < limit) {
    const t0 = performance.now();
    let logits: Float32Array | null;
    let pos: number;
    if (o.kvCache) {
      pos = toks.length - 1;
      logits = forward(cfg, wt, st, toks[pos], pos, true, o.int8);
    } else {
      // No cache: recompute every position from scratch, logits only for the last one.
      logits = null; pos = 0;
      for (pos = 0; pos < toks.length; pos++) logits = forward(cfg, wt, st, toks[pos], pos, pos === toks.length - 1, o.int8);
      pos = toks.length - 1;
    }
    const next = sample(logits!, { temperature: o.temperature, topK: o.topK }, rng, probBuf);
    const latencyMs = performance.now() - t0;
    // candidates: always show the model's own distribution at the chosen temperature (or T=1 for greedy)
    softmaxInto(logits!, probBuf, o.temperature > 0 ? o.temperature : 1);
    const topN = o.topN ?? 10;
    const top = topIndices(probBuf, topN).map((id) => ({ id, p: probBuf[id] }));
    let att = new Float32Array(0);
    if (o.wantAtt !== false) {
      const len = pos + 1;
      att = new Float32Array(cfg.nLayers * cfg.nHeads * len);
      for (let lh = 0; lh < cfg.nLayers * cfg.nHeads; lh++)
        att.set(st.attRec.subarray(lh * cfg.seqLen, lh * cfg.seqLen + len), lh * len);
    }
    if (next === 1) break; // BOS delimits sequences, as in run.c
    toks.push(next); out.push(next);
    const stop = await onStep({ id: next, pos, latencyMs, top, att, contextLen: pos + 1 });
    if (stop === true || next === 2) break;
  }
  return { tokens: out, prefillMs };
}
