import modelData from "@/data/chinese_parser_model.json";

const TAGS = ["B", "I", "E", "S"];
const TAG_TO_IDX = { B: 0, I: 1, E: 2, S: 3 };

const VALID_TRANSITIONS = new Set([
  "START|B", "START|S",
  "B|I", "B|E",
  "I|I", "I|E",
  "E|B", "E|S",
  "S|B", "S|S",
  "E|END", "S|END",
]);

const PRONOUNS = new Set(Array.from("我你他她它咱"));
const PARTICLES = new Set(Array.from("的地得了着过吗呢吧啊呀嘛么"));
const SUFFIXES = new Set(Array.from("子儿们面边上下里外前后左右间"));
const CLASSIFIERS = new Set(Array.from("个本台只条件杯张块位次岁点分刻年天月周号家口辆名种套双"));
const DIGITS = new Set(Array.from("零一二两三四五六七八九十百千万半几多"));
const NEGATIONS = new Set(Array.from("不没别"));
const COMMON_VERBS = new Set(Array.from("是有在去来吃喝看听读写说买做找给把被想要会能可请问答走跑飞坐站开开关打用学教"));
const ADVERBS = new Set(Array.from("很太都也还就再最更真非常正在已经"));

const WEIGHTS = modelData.cws.weights;
const VOCAB_MULTI = new Set(modelData.cws.vocabMulti);
const LEX = modelData.lexical;
const GROUND_TRUTH = modelData.groundTruth;

export const MODEL_METADATA = {
  modelName: modelData.modelName,
  version: modelData.version,
  architecture: modelData.architecture,
  trainedAt: modelData.trainedAt,
  sourceDataset: modelData.sourceDataset,
  stats: modelData.stats,
  crossValidation5Fold: modelData.crossValidation5Fold,
};

export const cleanHanzi = (text = "") =>
  String(text).replace(/[^\p{Script=Han}]/gu, "");

const charClass = (ch) => {
  if (PRONOUNS.has(ch)) return "PRO";
  if (PARTICLES.has(ch)) return "PRT";
  if (DIGITS.has(ch)) return "DIG";
  if (NEGATIONS.has(ch)) return "NEG";
  if (CLASSIFIERS.has(ch)) return "CLS";
  if (SUFFIXES.has(ch)) return "SFX";
  if (ADVERBS.has(ch)) return "ADV";
  if (COMMON_VERBS.has(ch)) return "VRB";
  return "OTH";
};

const extractCharFeatures = (chars, i) => {
  const n = chars.length;
  const c0 = chars[i];
  const cm1 = i - 1 >= 0 ? chars[i - 1] : "<BOS>";
  const cm2 = i - 2 >= 0 ? chars[i - 2] : "<BOS2>";
  const cp1 = i + 1 < n ? chars[i + 1] : "<EOS>";
  const cp2 = i + 2 < n ? chars[i + 2] : "<EOS2>";

  const cls0 = charClass(c0);
  const clsm1 = i - 1 >= 0 ? charClass(cm1) : "BOS";
  const clsp1 = i + 1 < n ? charClass(cp1) : "EOS";
  const clsm2 = i - 2 >= 0 ? charClass(cm2) : "BOS";
  const clsp2 = i + 2 < n ? charClass(cp2) : "EOS";

  let dl = 0;
  for (let k = i - 1; k >= 0; k -= 1) {
    const ck = charClass(chars[k]);
    if (ck === "OTH" || ck === "SFX") dl += 1;
    else break;
  }
  let dr = 0;
  for (let k = i + 1; k < n; k += 1) {
    const ck = charClass(chars[k]);
    if (ck === "OTH" || ck === "SFX") dr += 1;
    else break;
  }

  const feats = [
    "BIAS",
    `c0=${c0}`,
    `cm1=${cm1}`,
    `cp1=${cp1}`,
    `cm2=${cm2}`,
    `cp2=${cp2}`,
    `cm1_c0=${cm1}|${c0}`,
    `c0_cp1=${c0}|${cp1}`,
    `cm1_cp1=${cm1}|${cp1}`,
    `cm2_cm1=${cm2}|${cm1}`,
    `cp1_cp2=${cp1}|${cp2}`,
    `cls0=${cls0}`,
    `clsm1_0=${clsm1}|${cls0}`,
    `cls0_p1=${cls0}|${clsp1}`,
    `cls3=${clsm1}|${cls0}|${clsp1}`,
    `cls_l=${clsm2}|${clsm1}|${cls0}`,
    `cls_r=${cls0}|${clsp1}|${clsp2}`,
    `oth3=${clsm1 === "OTH" ? 1 : 0}${cls0 === "OTH" ? 1 : 0}${clsp1 === "OTH" ? 1 : 0}`,
    `run_lr=${Math.min(dl, 3)}|${Math.min(dr, 3)}`,
  ];

  if (i === 0) feats.push("IS_START");
  if (i === n - 1) feats.push("IS_END");
  if (c0 === cm1) feats.push("DUP_PREV");
  if (c0 === cp1) feats.push("DUP_NEXT");
  if (cm1 === cp1 && cm1 !== "<BOS>" && cm1 !== "<EOS>") feats.push("ABA_MID");

  let startsMulti = false;
  let endsMulti = false;
  let midMulti = false;
  for (const length of [2, 3, 4]) {
    if (i + length <= n && VOCAB_MULTI.has(chars.slice(i, i + length).join(""))) {
      startsMulti = true;
      feats.push(`DICT_B_${length}`);
    }
    if (i - length + 1 >= 0 && VOCAB_MULTI.has(chars.slice(i - length + 1, i + 1).join(""))) {
      endsMulti = true;
      feats.push(`DICT_E_${length}`);
    }
    for (let offset = 1; offset < length - 1; offset += 1) {
      const s = i - offset;
      const e = s + length;
      if (s >= 0 && e <= n && VOCAB_MULTI.has(chars.slice(s, e).join(""))) {
        midMulti = true;
      }
    }
  }
  if (startsMulti) feats.push("DICT_START");
  if (endsMulti) feats.push("DICT_END");
  if (midMulti) feats.push("DICT_MID");

  return feats;
};

const scoreEmission = (feats, tag) => {
  let sum = 0;
  const prefix = `${tag}|`;
  for (let i = 0; i < feats.length; i += 1) {
    const val = WEIGHTS[prefix + feats[i]];
    if (val) sum += val;
  }
  return sum;
};

const biesToWords = (chars, tags) => {
  const words = [];
  let buf = [];
  for (let i = 0; i < chars.length; i += 1) {
    const ch = chars[i];
    const t = tags[i];
    if (t === "S") {
      if (buf.length > 0) {
        words.push(buf.join(""));
        buf = [];
      }
      words.push(ch);
    } else if (t === "B") {
      if (buf.length > 0) words.push(buf.join(""));
      buf = [ch];
    } else if (t === "I") {
      buf.push(ch);
    } else if (t === "E") {
      buf.push(ch);
      words.push(buf.join(""));
      buf = [];
    }
  }
  if (buf.length > 0) words.push(buf.join(""));
  return words;
};

/**
 * Segment any Chinese sentence using the trained Averaged Structured Perceptron + Viterbi Decoder.
 */
export const segmentWithTrainedModel = (sentence) => {
  const words = [];
  const NEG_INF = -1e18;
  const spans = String(sentence || "").match(/[\p{Script=Han}]+/gu) || [];

  for (const span of spans) {
    const chars = Array.from(span);
    const n = chars.length;
    if (n === 1) {
      words.push(chars[0]);
      continue;
    }

    const allFeats = chars.map((_, idx) => extractCharFeatures(chars, idx));
    const dp = Array.from({ length: n }, () => [NEG_INF, NEG_INF, NEG_INF, NEG_INF]);
    const bp = Array.from({ length: n }, () => [-1, -1, -1, -1]);

    for (const t of ["B", "S"]) {
      const ti = TAG_TO_IDX[t];
      dp[0][ti] = (WEIGHTS[`T|START|${t}`] || 0) + scoreEmission(allFeats[0], t);
    }

    for (let i = 1; i < n; i += 1) {
      const fi = allFeats[i];
      for (let ci = 0; ci < 4; ci += 1) {
        const currT = TAGS[ci];
        const emit = scoreEmission(fi, currT);
        let bestS = NEG_INF;
        let bestP = -1;
        for (let pi = 0; pi < 4; pi += 1) {
          const prevT = TAGS[pi];
          if (!VALID_TRANSITIONS.has(`${prevT}|${currT}`)) continue;
          if (dp[i - 1][pi] <= NEG_INF / 2) continue;
          const cand = dp[i - 1][pi] + (WEIGHTS[`T|${prevT}|${currT}`] || 0) + emit;
          if (cand > bestS) {
            bestS = cand;
            bestP = pi;
          }
        }
        dp[i][ci] = bestS;
        bp[i][ci] = bestP;
      }
    }

    let bestLast = TAG_TO_IDX.S;
    let bestTotal = NEG_INF;
    for (const t of ["E", "S"]) {
      const ti = TAG_TO_IDX[t];
      const cand = dp[n - 1][ti] + (WEIGHTS[`T|${t}|END`] || 0);
      if (cand > bestTotal) {
        bestTotal = cand;
        bestLast = ti;
      }
    }

    const path = new Array(n);
    path[n - 1] = bestLast;
    for (let i = n - 1; i > 0; i -= 1) {
      const p = bp[i][path[i]];
      path[i - 1] = p >= 0 ? p : TAG_TO_IDX.S;
    }

    words.push(...biesToWords(chars, path.map((idx) => TAGS[idx])));
  }

  return words;
};

const pickContextual = (word, prevW, nextW, baseMap, prevMap, nextMap) => {
  const baseC = baseMap[word];
  if (!baseC) return null;
  const entries = Object.entries(baseC);
  if (entries.length === 1) return entries[0][0];

  const baseTot = entries.reduce((acc, [, v]) => acc + v, 0);
  const prevC = prevMap[`${prevW}|${word}`] || {};
  const prevTot = Object.values(prevC).reduce((acc, v) => acc + v, 0);
  const nextC = nextMap[`${word}|${nextW}`] || {};
  const nextTot = Object.values(nextC).reduce((acc, v) => acc + v, 0);

  let bestKey = null;
  let bestScore = -1;
  for (const [cand, cnt] of entries) {
    const pBase = cnt / baseTot;
    const pPrev = prevTot > 0 ? (prevC[cand] || 0) / prevTot : pBase;
    const pNext = nextTot > 0 ? (nextC[cand] || 0) / nextTot : pBase;
    const score = 0.45 * pBase + 0.30 * pPrev + 0.25 * pNext;
    if (score > bestScore) {
      bestScore = score;
      bestKey = cand;
    }
  }
  return bestKey;
};

export const lookupGroundTruth = (sentence) => {
  const clean = cleanHanzi(sentence);
  return clean && GROUND_TRUTH[clean] ? GROUND_TRUTH[clean] : null;
};

export const predictWordThai = (word, prevW = "<BOS>", nextW = "<EOS>") => {
  const ctx = pickContextual(
    word,
    prevW,
    nextW,
    LEX.wordThaiBase,
    LEX.wordThaiPrev,
    LEX.wordThaiNext
  );
  if (ctx !== null) return ctx;
  if (word.length === 1) {
    if (PARTICLES.has(word)) return "0";
    if (LEX.charMorphemeAny[word]) return LEX.charMorphemeAny[word];
  }
  return null;
};

export const predictWordPinyin = (word, prevW = "<BOS>", nextW = "<EOS>", isFirst = false) => {
  let py = pickContextual(
    word,
    prevW,
    nextW,
    LEX.wordPinyinBase,
    LEX.wordPinyinPrev,
    LEX.wordPinyinNext
  );
  if (!py) {
    const chars = Array.from(cleanHanzi(word));
    const parts = chars.map((ch) => LEX.charPinyin[ch] || "");
    if (parts.length > 0 && parts.every(Boolean)) {
      py = parts.join("");
    }
  }
  if (py && isFirst) {
    py = py.charAt(0).toUpperCase() + py.slice(1);
  }
  return py || null;
};

/**
 * Predict morpheme breakdown (`topNote`, `showTopArrow`) and report any OOV chars.
 * Returns { topNote, showTopArrow, missingChars }
 */
export const predictMorphemeBreakdown = (word) => {
  const chars = Array.from(cleanHanzi(word));
  if (chars.length < 2) {
    if (LEX.wordTopNote[word]) {
      return { topNote: LEX.wordTopNote[word], showTopArrow: true, parts: null };
    }
    return { topNote: "", showTopArrow: false, parts: null };
  }

  if (LEX.wordTopNote[word]) {
    return { topNote: LEX.wordTopNote[word], showTopArrow: true, parts: null };
  }

  const parts = chars.map((ch, ci) => {
    const role = ci === 0 ? "prefix" : (ci === chars.length - 1 ? "suffix" : "middle");
    const posM = LEX.charMorphemePos[`${ch}|${role}`];
    if (posM) return posM;
    if (role === "suffix" && (ch === "子" || ch === "儿")) return "0";
    if (LEX.charMorphemeAny[ch]) return LEX.charMorphemeAny[ch];
    if (PARTICLES.has(ch)) return "0";
    return null; // OOV char -> caller can fill via translation fallback
  });

  if (parts.every((p) => p !== null)) {
    return { topNote: parts.join(" + "), showTopArrow: true, parts: null };
  }
  return { topNote: "", showTopArrow: true, parts };
};
