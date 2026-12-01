// llama2.c BPE tokenizer (tokenizer.bin), ported from run.c.

export class Tokenizer {
  vocab: Uint8Array[] = [];
  scores: number[] = [];
  private lookup = new Map<string, number>();
  maxTokenLength = 0;
  bytePieces: number[] = [];
  constructor(buf: ArrayBuffer, public vocabSize: number) {
    const dv = new DataView(buf);
    let off = 0;
    this.maxTokenLength = dv.getInt32(off, true); off += 4;
    for (let i = 0; i < vocabSize; i++) {
      this.scores.push(dv.getFloat32(off, true)); off += 4;
      const len = dv.getInt32(off, true); off += 4;
      this.vocab.push(new Uint8Array(buf, off, len)); off += len;
    }
    for (let i = 0; i < vocabSize; i++) {
      const k = key(this.vocab[i]);
      // run.c uses sorted binary search; on duplicates any hit is fine, keep the first.
      if (!this.lookup.has(k)) this.lookup.set(k, i);
    }
  }

  encode(text: string, bos: boolean, eos: boolean): number[] {
    const tokens: number[] = [];
    if (bos) tokens.push(1);
    const bytes = new TextEncoder().encode(text);
    if (bytes.length > 0) {
      const sp = this.lookup.get(" ");
      if (sp !== undefined) tokens.push(sp);
    }
    // iterate utf-8 code points
    let i = 0;
    while (i < bytes.length) {
      let j = i + 1;
      while (j < bytes.length && (bytes[j] & 0xc0) === 0x80 && j - i < 4) j++;
      const id = this.lookup.get(key(bytes.subarray(i, j)));
      if (id !== undefined) tokens.push(id);
      else for (let k = i; k < j; k++) tokens.push(bytes[k] + 3);
      i = j;
    }
    // merge best pairs
    for (;;) {
      let bestScore = -1e10, bestId = -1, bestIdx = -1;
      for (let t = 0; t < tokens.length - 1; t++) {
        const a = this.vocab[tokens[t]], b = this.vocab[tokens[t + 1]];
        const m = new Uint8Array(a.length + b.length);
        m.set(a); m.set(b, a.length);
        const id = this.lookup.get(key(m));
        if (id !== undefined && this.scores[id] > bestScore) { bestScore = this.scores[id]; bestId = id; bestIdx = t; }
      }
      if (bestIdx === -1) break;
      tokens[bestIdx] = bestId;
      tokens.splice(bestIdx + 1, 1);
    }
    if (eos) tokens.push(2);
    return tokens;
  }

  /** Raw bytes for a token, following run.c's decode (strips the leading space after BOS, resolves <0xXX>). */
  pieceBytes(prev: number, token: number): Uint8Array {
    let p = this.vocab[token];
    if (prev === 1 && p.length > 0 && p[0] === 0x20) p = p.subarray(1);
    if (p.length === 6 && p[0] === 0x3c && p[1] === 0x30 && p[2] === 0x78 && p[5] === 0x3e) {
      const hex = String.fromCharCode(p[3], p[4]);
      const v = parseInt(hex, 16);
      if (!Number.isNaN(v)) return new Uint8Array([v]);
    }
    return p;
  }
}

function key(b: Uint8Array): string {
  let s = "";
  for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]);
  return s;
}

/** Streaming utf-8 decoder so multi-byte characters split across tokens render correctly. */
export class Utf8Stream {
  private d = new TextDecoder("utf-8");
  push(b: Uint8Array): string { return this.d.decode(b, { stream: true }); }
}

/** Human-readable label for a single token (for chips and bars). */
export function tokenLabel(tk: Tokenizer, id: number): string {
  if (id === 1) return "<s>";
  if (id === 2) return "</s>";
  const b = tk.pieceBytes(-1, id);
  const s = new TextDecoder("utf-8", { fatal: false }).decode(b);
  return s.replace(/\n/g, "\u21b5");
}
