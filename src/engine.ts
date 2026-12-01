// Hand-written llama2.c-compatible transformer inference engine.
// No dependencies. Runs in Node and in a browser Web Worker.

export const GS = 32; // int8 quantisation group size (288 and 768 are both divisible by 32)

export interface Config {
  dim: number; hiddenDim: number; nLayers: number; nHeads: number;
  nKvHeads: number; vocabSize: number; seqLen: number; sharedClassifier: boolean;
  headSize: number; kvDim: number;
}

export interface QT { q: Int8Array; s: Float32Array }

export interface FPWeights {
  tokenEmb: Float32Array;
  rmsAtt: Float32Array; rmsFfn: Float32Array; rmsFinal: Float32Array;
  wq: Float32Array; wk: Float32Array; wv: Float32Array; wo: Float32Array;
  w1: Float32Array; w2: Float32Array; w3: Float32Array;
  wcls: Float32Array;
}

export interface Q8Weights {
  tokenEmb: QT; // also the classifier when shared
  wq: QT[]; wk: QT[]; wv: QT[]; wo: QT[]; w1: QT[]; w2: QT[]; w3: QT[];
  wcls: QT;
  bytes: number;
}

export function parseCheckpoint(buf: ArrayBuffer): { cfg: Config; w: FPWeights } {
  const h = new Int32Array(buf, 0, 7);
  const vocabRaw = h[5];
  const cfg: Config = {
    dim: h[0], hiddenDim: h[1], nLayers: h[2], nHeads: h[3], nKvHeads: h[4],
    vocabSize: Math.abs(vocabRaw), seqLen: h[6], sharedClassifier: vocabRaw > 0,
    headSize: h[0] / h[3], kvDim: (h[0] * h[4]) / h[3],
  };
  const { dim, hiddenDim: hd, nLayers: L, vocabSize: V, seqLen, headSize, kvDim } = cfg;
  let off = 28;
  const take = (n: number): Float32Array => {
    const a = new Float32Array(buf, off, n);
    off += n * 4;
    return a;
  };
  const tokenEmb = take(V * dim);
  const rmsAtt = take(L * dim);
  const wq = take(L * dim * dim);
  const wk = take(L * dim * kvDim);
  const wv = take(L * dim * kvDim);
  const wo = take(L * dim * dim);
  const rmsFfn = take(L * dim);
  const w1 = take(L * dim * hd);
  const w2 = take(L * hd * dim);
  const w3 = take(L * dim * hd);
  const rmsFinal = take(dim);
  off += seqLen * (headSize / 2) * 4 * 2; // legacy RoPE tables, unused
  const wcls = cfg.sharedClassifier ? tokenEmb : take(V * dim);
  if (off > buf.byteLength) throw new Error("checkpoint is truncated");
  return { cfg, w: { tokenEmb, rmsAtt, rmsFfn, rmsFinal, wq, wk, wv, wo, w1, w2, w3, wcls } };
}

export function quantize(x: Float32Array, out?: QT): QT {
  const n = x.length;
  const r = out ?? { q: new Int8Array(n), s: new Float32Array(n / GS) };
  for (let g = 0; g < n / GS; g++) {
    let wmax = 0;
    const b = g * GS;
    for (let i = 0; i < GS; i++) { const a = Math.abs(x[b + i]); if (a > wmax) wmax = a; }
    const scale = wmax / 127 || 1e-12;
    r.s[g] = scale;
    for (let i = 0; i < GS; i++) r.q[b + i] = Math.round(x[b + i] / scale);
  }
  return r;
}

export function quantizeWeights(cfg: Config, w: FPWeights): Q8Weights {
  const { dim, hiddenDim: hd, nLayers: L, kvDim } = cfg;
  const per = (a: Float32Array, size: number) => {
    const r: QT[] = [];
    for (let l = 0; l < L; l++) r.push(quantize(a.subarray(l * size, (l + 1) * size)));
    return r;
  };
  const tokenEmb = quantize(w.tokenEmb);
  const q8: Q8Weights = {
    tokenEmb,
    wq: per(w.wq, dim * dim), wk: per(w.wk, dim * kvDim), wv: per(w.wv, dim * kvDim),
    wo: per(w.wo, dim * dim), w1: per(w.w1, dim * hd), w2: per(w.w2, hd * dim), w3: per(w.w3, dim * hd),
    wcls: cfg.sharedClassifier ? tokenEmb : quantize(w.wcls),
    bytes: 0,
  };
  const sz = (t: QT) => t.q.byteLength + t.s.byteLength;
  let b = sz(tokenEmb) + (cfg.sharedClassifier ? 0 : sz(q8.wcls));
  for (const arr of [q8.wq, q8.wk, q8.wv, q8.wo, q8.w1, q8.w2, q8.w3]) for (const t of arr) b += sz(t);
  // rmsnorm vectors stay fp32
  b += (2 * L * dim + dim) * 4;
  q8.bytes = b;
  return q8;
}

export function fp32Bytes(cfg: Config): number {
  const { dim, hiddenDim: hd, nLayers: L, vocabSize: V, kvDim } = cfg;
  let n = V * dim + (2 * L + 1) * dim + L * (2 * dim * dim + 2 * dim * kvDim + 3 * dim * hd);
  if (!cfg.sharedClassifier) n += V * dim;
  return n * 4;
}

export class RunState {
  x: Float32Array; xb: Float32Array; xb2: Float32Array; hb: Float32Array; hb2: Float32Array;
  q: Float32Array; k: Float32Array; v: Float32Array; att: Float32Array; logits: Float32Array;
  keyCache: Float32Array; valueCache: Float32Array;
  attRec: Float32Array; // softmaxed attention for the most recent forward pass: [layer][head][pos]
  xq: QT; hq: QT;
  constructor(public cfg: Config) {
    const { dim, hiddenDim, nLayers, nHeads, vocabSize, seqLen, kvDim } = cfg;
    this.x = new Float32Array(dim); this.xb = new Float32Array(dim); this.xb2 = new Float32Array(dim);
    this.hb = new Float32Array(hiddenDim); this.hb2 = new Float32Array(hiddenDim);
    this.q = new Float32Array(dim); this.k = new Float32Array(kvDim); this.v = new Float32Array(kvDim);
    this.att = new Float32Array(nHeads * seqLen);
    this.logits = new Float32Array(vocabSize);
    this.keyCache = new Float32Array(nLayers * seqLen * kvDim);
    this.valueCache = new Float32Array(nLayers * seqLen * kvDim);
    this.attRec = new Float32Array(nLayers * nHeads * seqLen);
    this.xq = { q: new Int8Array(dim), s: new Float32Array(dim / GS) };
    this.hq = { q: new Int8Array(hiddenDim), s: new Float32Array(hiddenDim / GS) };
  }
}

function rmsnorm(o: Float32Array, x: Float32Array, w: Float32Array, wOff: number, n: number) {
  let ss = 0;
  for (let j = 0; j < n; j++) ss += x[j] * x[j];
  ss = 1 / Math.sqrt(ss / n + 1e-5);
  for (let j = 0; j < n; j++) o[j] = w[wOff + j] * (ss * x[j]);
}

function softmax(x: Float32Array, off: number, size: number) {
  let max = x[off];
  for (let i = 1; i < size; i++) if (x[off + i] > max) max = x[off + i];
  let sum = 0;
  for (let i = 0; i < size; i++) { const e = Math.exp(x[off + i] - max); x[off + i] = e; sum += e; }
  for (let i = 0; i < size; i++) x[off + i] /= sum;
}

function matmul(out: Float32Array, x: Float32Array, w: Float32Array, wOff: number, n: number, d: number) {
  for (let i = 0; i < d; i++) {
    let v = 0;
    const r = wOff + i * n;
    for (let j = 0; j < n; j++) v += w[r + j] * x[j];
    out[i] = v;
  }
}

function matmulQ(out: Float32Array, xq: QT, w: QT, n: number, d: number) {
  const xqq = xq.q, xs = xq.s, wq = w.q, ws = w.s;
  const ng = n / GS;
  for (let i = 0; i < d; i++) {
    let v = 0;
    let a = i * n;
    let gi = i * ng;
    for (let j = 0, g = 0; g < ng; g++, j += GS, a += GS, gi++) {
      let iv = 0;
      for (let k = 0; k < GS; k += 4) {
        iv += xqq[j + k] * wq[a + k] + xqq[j + k + 1] * wq[a + k + 1] + xqq[j + k + 2] * wq[a + k + 2] + xqq[j + k + 3] * wq[a + k + 3];
      }
      v += iv * ws[gi] * xs[g];
    }
    out[i] = v;
  }
}

export interface Weights { fp: FPWeights; q8?: Q8Weights }

/**
 * One transformer step for `token` at position `pos`. Writes K/V for `pos` into the cache and
 * records softmaxed attention per layer/head in s.attRec. Returns logits, or null when skipped.
 */
export function forward(cfg: Config, wt: Weights, s: RunState, token: number, pos: number,
  wantLogits: boolean, int8: boolean): Float32Array | null {
  const { dim, hiddenDim, nLayers, nHeads, nKvHeads, seqLen, headSize, kvDim, vocabSize } = cfg;
  const w = wt.fp, q8 = int8 ? wt.q8! : null;
  if (int8 && !q8) throw new Error("int8 weights not built");
  const kvMul = nHeads / nKvHeads;
  const x = s.x;

  if (q8) {
    const t = q8.tokenEmb;
    const b = token * dim;
    for (let i = 0; i < dim; i++) x[i] = t.q[b + i] * t.s[((b + i) / GS) | 0];
  } else {
    x.set(w.tokenEmb.subarray(token * dim, (token + 1) * dim));
  }

  for (let l = 0; l < nLayers; l++) {
    rmsnorm(s.xb, x, w.rmsAtt, l * dim, dim);
    const loff = l * seqLen * kvDim;
    if (q8) {
      quantize(s.xb, s.xq);
      matmulQ(s.q, s.xq, q8.wq[l], dim, dim);
      matmulQ(s.k, s.xq, q8.wk[l], dim, kvDim);
      matmulQ(s.v, s.xq, q8.wv[l], dim, kvDim);
    } else {
      matmul(s.q, s.xb, w.wq, l * dim * dim, dim, dim);
      matmul(s.k, s.xb, w.wk, l * dim * kvDim, dim, kvDim);
      matmul(s.v, s.xb, w.wv, l * dim * kvDim, dim, kvDim);
    }
    // RoPE
    for (let i = 0; i < dim; i += 2) {
      const hd = i % headSize;
      const freq = 1 / Math.pow(10000, hd / headSize);
      const val = pos * freq;
      const fcr = Math.cos(val), fci = Math.sin(val);
      const rot = i < kvDim ? 2 : 1;
      for (let v = 0; v < rot; v++) {
        const vec = v === 0 ? s.q : s.k;
        const v0 = vec[i], v1 = vec[i + 1];
        vec[i] = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
      }
    }
    s.keyCache.set(s.k, loff + pos * kvDim);
    s.valueCache.set(s.v, loff + pos * kvDim);

    const scale = 1 / Math.sqrt(headSize);
    for (let h = 0; h < nHeads; h++) {
      const qo = h * headSize;
      const ao = h * seqLen;
      const kvh = ((h / kvMul) | 0) * headSize;
      for (let t = 0; t <= pos; t++) {
        const ko = loff + t * kvDim + kvh;
        let sc = 0;
        for (let i = 0; i < headSize; i++) sc += s.q[qo + i] * s.keyCache[ko + i];
        s.att[ao + t] = sc * scale;
      }
      softmax(s.att, ao, pos + 1);
      const rec = (l * nHeads + h) * seqLen;
      for (let t = 0; t <= pos; t++) s.attRec[rec + t] = s.att[ao + t];
      for (let i = 0; i < headSize; i++) s.xb[qo + i] = 0;
      for (let t = 0; t <= pos; t++) {
        const vo = loff + t * kvDim + kvh;
        const a = s.att[ao + t];
        for (let i = 0; i < headSize; i++) s.xb[qo + i] += a * s.valueCache[vo + i];
      }
    }
    if (q8) {
      quantize(s.xb, s.xq);
      matmulQ(s.xb2, s.xq, q8.wo[l], dim, dim);
    } else {
      matmul(s.xb2, s.xb, w.wo, l * dim * dim, dim, dim);
    }
    for (let i = 0; i < dim; i++) x[i] += s.xb2[i];

    rmsnorm(s.xb, x, w.rmsFfn, l * dim, dim);
    if (q8) {
      quantize(s.xb, s.xq);
      matmulQ(s.hb, s.xq, q8.w1[l], dim, hiddenDim);
      matmulQ(s.hb2, s.xq, q8.w3[l], dim, hiddenDim);
    } else {
      matmul(s.hb, s.xb, w.w1, l * dim * hiddenDim, dim, hiddenDim);
      matmul(s.hb2, s.xb, w.w3, l * dim * hiddenDim, dim, hiddenDim);
    }
    for (let i = 0; i < hiddenDim; i++) {
      const v = s.hb[i];
      s.hb[i] = v * (1 / (1 + Math.exp(-v))) * s.hb2[i];
    }
    if (q8) {
      quantize(s.hb, s.hq);
      matmulQ(s.xb, s.hq, q8.w2[l], hiddenDim, dim);
    } else {
      matmul(s.xb, s.hb, w.w2, l * dim * hiddenDim, hiddenDim, dim);
    }
    for (let i = 0; i < dim; i++) x[i] += s.xb[i];
  }
  if (!wantLogits) return null;
  rmsnorm(x, x, w.rmsFinal, 0, dim);
  if (q8) {
    quantize(x, s.xq);
    matmulQ(s.logits, s.xq, q8.wcls, dim, vocabSize);
  } else {
    matmul(s.logits, x, w.wcls, 0, dim, vocabSize);
  }
  return s.logits;
}

// ---------- sampling ----------

/** xorshift64* exactly as in llama2.c run.c, so seeded runs match the C reference. */
export class Rng {
  private st: bigint;
  private static M = (1n << 64n) - 1n;
  constructor(seed: number) { this.st = BigInt(Math.floor(seed)) & Rng.M; if (this.st === 0n) this.st = 1n; }
  u32(): number {
    let s = this.st;
    s ^= s >> 12n;
    s ^= (s << 25n) & Rng.M;
    s ^= s >> 27n;
    this.st = s;
    return Number(((s * 0x2545F4914F6CDD1Dn) & Rng.M) >> 32n);
  }
  f32(): number { return Math.fround((this.u32() >>> 8) / 16777216); }
}

export interface SampleOpts { temperature: number; topK: number }

/** Returns the probability distribution actually sampled from, as sparse (ids, probs) top candidates. */
export function sample(logits: Float32Array, o: SampleOpts, rng: Rng, probBuf: Float32Array): number {
  const n = logits.length;
  if (o.temperature <= 0) {
    let best = 0, bv = logits[0];
    for (let i = 1; i < n; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
  }
  for (let i = 0; i < n; i++) probBuf[i] = logits[i] / o.temperature;
  softmax(probBuf, 0, n);
  const coin = rng.f32();
  if (o.topK > 0 && o.topK < n) {
    const idx = topIndices(probBuf, o.topK);
    let mass = 0;
    for (const i of idx) mass += probBuf[i];
    let cdf = 0;
    const r = coin * mass;
    for (const i of idx) { cdf += probBuf[i]; if (r < cdf) return i; }
    return idx[idx.length - 1];
  }
  let cdf = 0;
  for (let i = 0; i < n; i++) { cdf += probBuf[i]; if (coin < cdf) return i; }
  return n - 1;
}

export function topIndices(a: Float32Array, k: number): number[] {
  const idx: number[] = [];
  const val: number[] = [];
  for (let i = 0; i < a.length; i++) {
    const v = a[i];
    if (idx.length === k && v <= val[k - 1]) continue;
    let p = idx.length < k ? idx.length : k - 1;
    while (p > 0 && val[p - 1] < v) { if (p < k) { idx[p] = idx[p - 1]; val[p] = val[p - 1]; } p--; }
    idx[p] = i; val[p] = v;
  }
  return idx;
}

/** Softmax (temperature 1) of raw logits into out; returns out. */
export function softmaxInto(logits: Float32Array, out: Float32Array, temp = 1): Float32Array {
  for (let i = 0; i < logits.length; i++) out[i] = logits[i] / temp;
  softmax(out, 0, logits.length);
  return out;
}
