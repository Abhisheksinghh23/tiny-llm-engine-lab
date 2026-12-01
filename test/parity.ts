import { readFileSync } from "fs";
import { execFileSync } from "child_process";
import { parseCheckpoint, quantizeWeights, RunState, fp32Bytes } from "../src/engine";
import { Tokenizer, Utf8Stream } from "../src/tokenizer";
import { generate } from "../src/session";

const buf = readFileSync("stories15M.bin");
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
const { cfg, w } = parseCheckpoint(ab);
const tkb = readFileSync("tokenizer.bin");
const tk = new Tokenizer(tkb.buffer.slice(tkb.byteOffset, tkb.byteOffset + tkb.byteLength) as ArrayBuffer, cfg.vocabSize);
const wt = { fp: w, q8: quantizeWeights(cfg, w) };
console.log("cfg", JSON.stringify(cfg), "fp32 MB", (fp32Bytes(cfg) / 1e6).toFixed(1), "int8 MB", (wt.q8.bytes / 1e6).toFixed(1));

async function run(prompt: string, o: { temp: number; topK?: number; seed: number; n: number; cache: boolean; int8: boolean }) {
  const st = new RunState(cfg);
  const u = new Utf8Stream();
  let text = "", prev = 1;
  const ids = tk.encode(prompt, true, false);
  for (let i = 1; i < ids.length; i++) { text += u.push(tk.pieceBytes(prev, ids[i])); prev = ids[i]; }
  const t0 = performance.now();
  const r = await generate(cfg, wt, st, { promptTokens: ids, maxNew: o.n, temperature: o.temp, topK: o.topK ?? 0, seed: o.seed, kvCache: o.cache, int8: o.int8, wantAtt: false }, (s) => {
    text += u.push(tk.pieceBytes(prev, s.id)); prev = s.id;
  });
  return { text, ids, tokens: r.tokens, ms: performance.now() - t0 };
}
function ref(prompt: string, temp: number, seed: number, n: number) {
  const args = ["stories15M.bin", "-t", String(temp), "-s", String(seed), "-n", String(n), "-p", "1.0", "-i", prompt];
  const out = execFileSync("./run", args, { encoding: "utf8" });
  return out.replace(/\nachieved tok\/s:.*\n?$/, "");
}
(async () => {
  let fail = 0;
  const check = (name: string, ok: boolean, extra = "") => { console.log(ok ? "PASS" : "FAIL", name, extra); if (!ok) fail++; };
  // tokenizer parity: known ids from run.c behaviour
  console.log("encode sample", JSON.stringify(tk.encode("Once upon a time", true, false)));
  for (const [prompt, temp, seed, n] of [["Once upon a time", 0, 1, 200], ["Lily and Tom went to the park", 0, 1, 150], ["", 0, 7, 100], ["The dog said: \"Café!\" and ran", 0, 1, 80], ["One day, a little girl", 1.0, 42, 120], ["Tim had a red ball", 0.8, 1234, 120]] as const) {
    const r = await run(prompt, { temp, seed, n, cache: true, int8: false });
    const refText = ref(prompt, temp, seed, r.ids.length + r.tokens.length);
    // run.c -n counts total steps including prompt tokens
    const same = r.text === refText.slice(0, r.text.length) || refText.startsWith(r.text);
    let div = -1; for (let i = 0; i < Math.min(r.text.length, refText.length); i++) if (r.text[i] !== refText[i]) { div = i; break; }
    check(`fp32 vs run.c prompt=${JSON.stringify(prompt)} T=${temp} seed=${seed}`, div === -1 && Math.abs(r.text.length - refText.length) < 8, `len ${r.text.length}/${refText.length} firstDiff ${div} ${(r.tokens.length / (r.ms / 1000)).toFixed(1)} tok/s`);
    if (div !== -1) console.log(" js :", JSON.stringify(r.text.slice(Math.max(0, div - 20), div + 40)), "\n c  :", JSON.stringify(refText.slice(Math.max(0, div - 20), div + 40)));
  }
  // cache vs no-cache must be bit-for-bit the same
  const a = await run("Once upon a time", { temp: 0, seed: 1, n: 40, cache: true, int8: false });
  const b = await run("Once upon a time", { temp: 0, seed: 1, n: 40, cache: false, int8: false });
  check("cache on == cache off (fp32)", a.text === b.text, `cache ${(a.tokens.length / (a.ms / 1000)).toFixed(1)} tok/s, nocache ${(b.tokens.length / (b.ms / 1000)).toFixed(1)} tok/s`);
  const c = await run("Once upon a time", { temp: 0, seed: 1, n: 200, cache: true, int8: true });
  const d = await run("Once upon a time", { temp: 0, seed: 1, n: 200, cache: true, int8: false });
  let div = 0; while (div < Math.min(c.tokens.length, d.tokens.length) && c.tokens[div] === d.tokens[div]) div++;
  console.log("int8 text:", JSON.stringify(c.text.slice(0, 200)));
  check("int8 coherent", c.text.length > 100, `int8 ${(c.tokens.length / (c.ms / 1000)).toFixed(1)} tok/s vs fp32 ${(d.tokens.length / (d.ms / 1000)).toFixed(1)}; first token divergence at ${div}/${d.tokens.length}`);
  process.exit(fail ? 1 : 0);
})();
