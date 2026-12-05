#!/usr/bin/env python3
"""
Chinese Sentence Breakdown Model Trainer (HSK 300 v3)
====================================================
Extracts all structured Chinese-Thai-Pinyin-Morpheme data from
`/Users/macbook/Downloads/HSK 300 ประโยค 3` (.docx files),
trains a complete multi-component NLP model:
  1. Averaged Structured Perceptron + Viterbi Decoder (BIES Chinese Word Segmentation)
  2. Context-Aware Pinyin Disambiguation & Character Backoff Model
  3. Context-Aware Thai Gloss Model (Trigram/Bigram/Unigram smoothed)
  4. Positional Morpheme Composer & Top-Arrow Classifier (literal char-by-char breakdown)
  5. Exact Ground-Truth Memory Index + LLM Fine-Tuning JSONL Exporter

Evaluates with 5-fold Cross-Validation and exports a portable model artifact
(`chinese_parser_model.json`) usable from both Python and Node.js/Next.js.
"""

import glob
import json
import math
import os
import random
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone

SOURCE_DIR = "/Users/macbook/Downloads/HSK 300 ประโยค 3"
APP_DIR = "/Users/macbook/Downloads/HSK 300 ประโยค 2/chinese-app"
MODEL_OUT_DIR = os.path.join(APP_DIR, "ml-model")
MIRROR_OUT_DIR = os.path.join(SOURCE_DIR, "chinese-parser-model")
APP_DATA_DIR = os.path.join(APP_DIR, "src", "data")
AI_TRAIN_DIR = os.path.join(APP_DIR, "ai-training")

HAN_RE = re.compile(r"[\u4e00-\u9fff]")
THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
PINYIN_TONE_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")

TAGS = ["B", "I", "E", "S"]
TAG_TO_IDX = {t: i for i, t in enumerate(TAGS)}

# Valid BIES transitions
VALID_TRANSITIONS = {
    ("START", "B"), ("START", "S"),
    ("B", "I"), ("B", "E"),
    ("I", "I"), ("I", "E"),
    ("E", "B"), ("E", "S"),
    ("S", "B"), ("S", "S"),
    ("E", "END"), ("S", "END"),
}

PRONOUNS = set("我你他她它咱")
PARTICLES = set("的地得了着过吗呢吧啊呀嘛么")
SUFFIXES = set("子儿们面边上下里外前后左右间")
CLASSIFIERS = set("个本台只条件杯张块位次岁点分刻年天月周号家口辆名种套双")
DIGITS = set("零一二两三四五六七八九十百千万半几多")
NEGATIONS = set("不没别")
COMMON_VERBS = set("是有在去来吃喝看听读写说买做找给把被想要会能可请问答走跑飞坐站开开关打用学教")
ADVERBS = set("很太都也还就再最更真非常正在已经")


def has_han(text: str) -> bool:
    return bool(HAN_RE.search(text or ""))


def clean_hanzi_only(text: str) -> str:
    return "".join(HAN_RE.findall(text or ""))


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def parse_table_to_blocks(rows):
    """
    Dynamically detect the Hanzi row in any 5-, 6-, 7-, or 8-row Word table,
    then extract topNote, showTopArrow, thai, hanzi, pinyin for every column.
    """
    if not rows:
        return []

    # Find the row with the highest number of Chinese-character cells
    best_idx = -1
    best_score = -1
    for r_idx, row in enumerate(rows):
        score = sum(1 for cell in row if has_han(cell))
        # Prefer rows where non-empty cells are mostly hanzi (not mixed with Thai)
        pure_han = sum(1 for cell in row if has_han(cell) and not THAI_RE.search(cell))
        weighted = pure_han * 2 + score
        if weighted > best_score and score > 0:
            best_score = weighted
            best_idx = r_idx

    if best_idx < 0:
        return []

    hanzi_row = rows[best_idx]
    ncols = len(hanzi_row)

    def get_row(idx):
        if 0 <= idx < len(rows):
            r = rows[idx]
            if len(r) < ncols:
                return r + [""] * (ncols - len(r))
            return r[:ncols]
        return [""] * ncols

    # Pinyin is typically at best_idx + 2 (with arrows at best_idx + 1)
    pinyin_row = get_row(best_idx + 2)
    # Thai word gloss is typically at best_idx - 2 (with arrows at best_idx - 1)
    thai_row = get_row(best_idx - 2)

    # Top arrow & topNote are at best_idx - 3 and best_idx - 4
    top_arrow_row = get_row(best_idx - 3)
    top_note_row = get_row(best_idx - 4)

    blocks = []
    for c in range(ncols):
        hz = normalize_spaces(hanzi_row[c]).replace(" ", "")
        if not hz:
            continue
        py = normalize_spaces(pinyin_row[c])
        th = normalize_spaces(thai_row[c])
        tn = normalize_spaces(top_note_row[c])
        ta = "↑" in (top_arrow_row[c] or "") or bool(tn)
        blocks.append({
            "topNote": tn,
            "showTopArrow": bool(ta and tn),
            "thai": th,
            "hanzi": hz,
            "pinyin": py,
        })
    return blocks


def extract_docx_items(path: str):
    with zipfile.ZipFile(path) as z:
        xml_content = z.read("word/document.xml")
    tree = ET.fromstring(xml_content)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    body = tree.find("w:body", ns)

    raw_items = []
    cur = {"index": "", "num_raw": None, "tables": [], "paras": []}

    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            txt = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
            if not txt:
                continue
            # Match index like "1.", "121.เอย", "140.ตูน", "201."
            m = re.match(r"^(\d+)\.(?:[^\u4e00-\u9fffA-Za-z0-9]*|[\u0e00-\u0e7f\s]*)$", txt)
            if m and len(txt) <= 15:
                if cur["tables"]:
                    raw_items.append(cur)
                cur = {
                    "index": f"{m.group(1)}.",
                    "num_raw": int(m.group(1)),
                    "tables": [],
                    "paras": [],
                }
            elif re.match(r"^HSK\s*Week", txt, re.I):
                continue
            else:
                # Merge stray standalone punctuation like "." onto previous paragraph
                if txt in (".", "。", "?", "!", "？", "！") and cur["paras"]:
                    cur["paras"][-1] = cur["paras"][-1] + txt
                else:
                    cur["paras"].append(txt)
        elif tag == "tbl":
            rows = []
            for tr in child.findall(".//w:tr", ns):
                cells = [
                    " ".join(
                        "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                        for p in tc.findall(".//w:p", ns)
                    ).strip()
                    for tc in tr.findall(".//w:tc", ns)
                ]
                rows.append(cells)
            if cur["paras"] and cur["tables"]:
                raw_items.append(cur)
                cur = {"index": "", "num_raw": None, "tables": [rows], "paras": []}
            else:
                cur["tables"].append(rows)

    if cur["tables"]:
        raw_items.append(cur)

    parsed = []
    for it in raw_items:
        blocks = []
        for tbl in it["tables"]:
            blocks.extend(parse_table_to_blocks(tbl))
        if not blocks:
            continue

        paras = it["paras"]
        hanzi_sent = paras[0] if len(paras) > 0 else "".join(b["hanzi"] for b in blocks)
        pinyin_sent = paras[1] if len(paras) > 1 else " ".join(b["pinyin"] for b in blocks if b["pinyin"])
        english_sent = paras[2] if len(paras) > 2 else ""
        thai_sent = paras[3] if len(paras) > 3 else ""

        # Fix #280 missing English/Thai in Week14
        if clean_hanzi_only(hanzi_sent) == "我走路去上学" and not english_sent:
            english_sent = "I walk to school."
            thai_sent = "ฉันเดินไปโรงเรียน"

        parsed.append({
            "index": it["index"],
            "num_raw": it["num_raw"],
            "sentence": {
                "index": it["index"],
                "hanzi": hanzi_sent,
                "pinyin": pinyin_sent,
                "english": english_sent,
                "thai": thai_sent,
            },
            "blocks": blocks,
        })
    return parsed


def load_all_hsk3_data():
    """
    Load all 15 Week*.docx files (primary latest curated 300 sentences)
    and merge any unique extra sentences from `ที่แปะ 300 ประโยค2.docx`.
    """
    week_files = sorted(
        glob.glob(os.path.join(SOURCE_DIR, "Week*.docx")),
        key=lambda x: int(re.search(r"Week(\d+)", os.path.basename(x)).group(1)),
    )

    hsk300 = []
    seen_clean = {}
    seq = 0

    for wf in week_files:
        w = int(re.search(r"Week(\d+)", os.path.basename(wf)).group(1))
        items = extract_docx_items(wf)
        for it in items:
            seq += 1
            num = it["num_raw"] if it["num_raw"] is not None else seq
            entry = {
                "id": f"hsk-{seq}",
                "week": w,
                "num": seq,
                "source": os.path.basename(wf),
                "sentence": {
                    "index": f"{seq}.",
                    "hanzi": it["sentence"]["hanzi"],
                    "pinyin": it["sentence"]["pinyin"],
                    "english": it["sentence"]["english"],
                    "thai": it["sentence"]["thai"],
                },
                "blocks": it["blocks"],
            }
            hsk300.append(entry)
            c = clean_hanzi_only(entry["sentence"]["hanzi"])
            if c:
                seen_clean[c] = entry

    # Also parse ที่แปะ 300 ประโยค2.docx for extra unique sentences
    extra_entries = []
    tape_path = os.path.join(SOURCE_DIR, "ที่แปะ 300 ประโยค2.docx")
    if os.path.exists(tape_path):
        tape_items = extract_docx_items(tape_path)
        for it in tape_items:
            c = clean_hanzi_only(it["sentence"]["hanzi"])
            if c and c not in seen_clean:
                seq += 1
                entry = {
                    "id": f"hsk-extra-{seq}",
                    "week": 16,
                    "num": seq,
                    "source": os.path.basename(tape_path),
                    "sentence": {
                        "index": f"{seq}.",
                        "hanzi": it["sentence"]["hanzi"],
                        "pinyin": it["sentence"]["pinyin"],
                        "english": it["sentence"]["english"],
                        "thai": it["sentence"]["thai"],
                    },
                    "blocks": it["blocks"],
                }
                extra_entries.append(entry)
                seen_clean[c] = entry

    all_records = hsk300 + extra_entries
    return hsk300, all_records


# ==============================================================================
# 1. AVERAGED STRUCTURED PERCEPTRON + VITERBI DECODER FOR CHINESE WORD SEGMENTATION
# ==============================================================================

def words_to_bies(words):
    chars = []
    tags = []
    for w in words:
        w_chars = [ch for ch in w if HAN_RE.match(ch)]
        if not w_chars:
            continue
        if len(w_chars) == 1:
            chars.append(w_chars[0])
            tags.append("S")
        else:
            for idx, ch in enumerate(w_chars):
                chars.append(ch)
                if idx == 0:
                    tags.append("B")
                elif idx == len(w_chars) - 1:
                    tags.append("E")
                else:
                    tags.append("I")
    return chars, tags


def bies_to_words(chars, tags):
    words = []
    buf = []
    for ch, t in zip(chars, tags):
        if t == "S":
            if buf:
                words.append("".join(buf))
                buf = []
            words.append(ch)
        elif t == "B":
            if buf:
                words.append("".join(buf))
            buf = [ch]
        elif t == "I":
            buf.append(ch)
        elif t == "E":
            buf.append(ch)
            words.append("".join(buf))
            buf = []
    if buf:
        words.append("".join(buf))
    return words


def char_class(ch: str) -> str:
    if ch in PRONOUNS:
        return "PRO"
    if ch in PARTICLES:
        return "PRT"
    if ch in DIGITS:
        return "DIG"
    if ch in NEGATIONS:
        return "NEG"
    if ch in CLASSIFIERS:
        return "CLS"
    if ch in SUFFIXES:
        return "SFX"
    if ch in ADVERBS:
        return "ADV"
    if ch in COMMON_VERBS:
        return "VRB"
    return "OTH"


def extract_char_features(chars, i, vocab_multi=None):
    """Rich lexical & contextual features for character position i."""
    n = len(chars)
    c0 = chars[i]
    cm1 = chars[i - 1] if i - 1 >= 0 else "<BOS>"
    cm2 = chars[i - 2] if i - 2 >= 0 else "<BOS2>"
    cp1 = chars[i + 1] if i + 1 < n else "<EOS>"
    cp2 = chars[i + 2] if i + 2 < n else "<EOS2>"

    cls0 = char_class(c0)
    clsm1 = char_class(cm1) if i - 1 >= 0 else "BOS"
    clsp1 = char_class(cp1) if i + 1 < n else "EOS"
    clsm2 = char_class(cm2) if i - 2 >= 0 else "BOS"
    clsp2 = char_class(cp2) if i + 2 < n else "EOS"

    # Distance to nearest boundary character left & right (content run length)
    dl = 0
    for k in range(i - 1, -1, -1):
        if char_class(chars[k]) in ("OTH", "SFX"):
            dl += 1
        else:
            break
    dr = 0
    for k in range(i + 1, n):
        if char_class(chars[k]) in ("OTH", "SFX"):
            dr += 1
        else:
            break

    feats = [
        "BIAS",
        f"c0={c0}",
        f"cm1={cm1}",
        f"cp1={cp1}",
        f"cm2={cm2}",
        f"cp2={cp2}",
        f"cm1_c0={cm1}|{c0}",
        f"c0_cp1={c0}|{cp1}",
        f"cm1_cp1={cm1}|{cp1}",
        f"cm2_cm1={cm2}|{cm1}",
        f"cp1_cp2={cp1}|{cp2}",
        f"cls0={cls0}",
        f"clsm1_0={clsm1}|{cls0}",
        f"cls0_p1={cls0}|{clsp1}",
        f"cls3={clsm1}|{cls0}|{clsp1}",
        f"cls_l={clsm2}|{clsm1}|{cls0}",
        f"cls_r={cls0}|{clsp1}|{clsp2}",
        f"oth3={int(clsm1 == 'OTH')}{int(cls0 == 'OTH')}{int(clsp1 == 'OTH')}",
        f"run_lr={min(dl, 3)}|{min(dr, 3)}",
    ]

    if i == 0:
        feats.append("IS_START")
    if i == n - 1:
        feats.append("IS_END")
    if c0 == cm1:
        feats.append("DUP_PREV")
    if c0 == cp1:
        feats.append("DUP_NEXT")
    if cm1 == cp1 and cm1 not in ("<BOS>", "<EOS>"):
        feats.append("ABA_MID")

    # Dictionary boundary features (generalizes cleanly via vocab_multi)
    if vocab_multi:
        starts_multi = False
        ends_multi = False
        mid_multi = False
        for length in (2, 3, 4):
            if i + length <= n and "".join(chars[i : i + length]) in vocab_multi:
                starts_multi = True
                feats.append(f"DICT_B_{length}")
            if i - length + 1 >= 0 and "".join(chars[i - length + 1 : i + 1]) in vocab_multi:
                ends_multi = True
                feats.append(f"DICT_E_{length}")
            for offset in range(1, length - 1):
                s = i - offset
                e = s + length
                if s >= 0 and e <= n and "".join(chars[s:e]) in vocab_multi:
                    mid_multi = True
        if starts_multi:
            feats.append("DICT_START")
        if ends_multi:
            feats.append("DICT_END")
        if mid_multi:
            feats.append("DICT_MID")

    return feats


class StructuredPerceptronCWS:
    """Averaged Structured Perceptron with exact Viterbi decoding for BIES CWS."""

    def __init__(self):
        self.weights = defaultdict(float)  # key: f"{tag}|{feat}" or f"T|{prev}|{curr}"
        self._totals = defaultdict(float)
        self._tstamp = defaultdict(int)
        self._step = 0
        self.vocab_multi = set()

    def _score_emission(self, feats, tag):
        w = self.weights
        s = 0.0
        prefix = f"{tag}|"
        for f in feats:
            val = w.get(prefix + f)
            if val:
                s += val
        return s

    def viterbi_decode(self, chars):
        n = len(chars)
        if n == 0:
            return []
        if n == 1:
            return ["S"]

        w = self.weights
        NEG_INF = -1e18

        # Precompute features
        all_feats = [extract_char_features(chars, i, self.vocab_multi) for i in range(n)]

        # dp[i][t] = best score ending at pos i with tag t
        dp = [[NEG_INF] * 4 for _ in range(n)]
        bp = [[-1] * 4 for _ in range(n)]

        # Init position 0 (only B or S allowed)
        for t in ("B", "S"):
            ti = TAG_TO_IDX[t]
            dp[0][ti] = w.get(f"T|START|{t}", 0.0) + self._score_emission(all_feats[0], t)

        # Recursion
        for i in range(1, n):
            fi = all_feats[i]
            for curr_t in TAGS:
                ci = TAG_TO_IDX[curr_t]
                emit = self._score_emission(fi, curr_t)
                best_s = NEG_INF
                best_p = -1
                for prev_t in TAGS:
                    if (prev_t, curr_t) not in VALID_TRANSITIONS:
                        continue
                    pi = TAG_TO_IDX[prev_t]
                    if dp[i - 1][pi] <= NEG_INF / 2:
                        continue
                    cand = dp[i - 1][pi] + w.get(f"T|{prev_t}|{curr_t}", 0.0) + emit
                    if cand > best_s:
                        best_s = cand
                        best_p = pi
                dp[i][ci] = best_s
                bp[i][ci] = best_p

        # Terminate (only E or S allowed at n-1)
        best_last = TAG_TO_IDX["S"]
        best_total = NEG_INF
        for t in ("E", "S"):
            ti = TAG_TO_IDX[t]
            cand = dp[n - 1][ti] + w.get(f"T|{t}|END", 0.0)
            if cand > best_total:
                best_total = cand
                best_last = ti

        # Backtrack
        path = [0] * n
        path[n - 1] = best_last
        for i in range(n - 1, 0, -1):
            path[i - 1] = bp[i][path[i]]
            if path[i - 1] < 0:
                path[i - 1] = TAG_TO_IDX["S"]

        return [TAGS[idx] for idx in path]

    def _update_weight(self, key, delta):
        self._totals[key] += (self._step - self._tstamp[key]) * self.weights[key]
        self._tstamp[key] = self._step
        self.weights[key] += delta

    def train(self, dataset, epochs=24, seed=42, dict_dropout=0.70):
        # Build multi-character lexicon from training fold ONLY (no leakage!)
        full_vocab = set()
        for chars, tags in dataset:
            for w in bies_to_words(chars, tags):
                if len(w) >= 2:
                    full_vocab.add(w)

        rng = random.Random(seed)
        indices = list(range(len(dataset)))

        for ep in range(epochs):
            rng.shuffle(indices)
            errors = 0
            for idx in indices:
                chars, gold_tags = dataset[idx]
                if not chars:
                    continue
                self._step += 1
                # Dictionary-feature dropout prevents memorizing training vocab
                # and forces the perceptron to learn generalizable morphological patterns.
                if dict_dropout > 0.0:
                    self.vocab_multi = {w for w in full_vocab if rng.random() > dict_dropout}
                else:
                    self.vocab_multi = full_vocab
                pred_tags = self.viterbi_decode(chars)
                if pred_tags != gold_tags:
                    errors += 1
                    all_feats = [extract_char_features(chars, i, self.vocab_multi) for i in range(len(chars))]
                    # Update emission weights
                    for i, (gt, pt) in enumerate(zip(gold_tags, pred_tags)):
                        if gt != pt:
                            for f in all_feats[i]:
                                self._update_weight(f"{gt}|{f}", 1.0)
                                self._update_weight(f"{pt}|{f}", -1.0)
                    # Update transition weights
                    gold_seq = ["START"] + gold_tags + ["END"]
                    pred_seq = ["START"] + pred_tags + ["END"]
                    for a, b in zip(gold_seq[:-1], gold_seq[1:]):
                        self._update_weight(f"T|{a}|{b}", 1.0)
                    for a, b in zip(pred_seq[:-1], pred_seq[1:]):
                        self._update_weight(f"T|{a}|{b}", -1.0)

        # Average weights and restore full trained vocabulary for inference
        averaged = {}
        for k, val in self.weights.items():
            total = self._totals[k] + (self._step - self._tstamp[k]) * val
            avg = round(total / max(1, self._step), 5)
            if abs(avg) >= 1e-4:
                averaged[k] = avg
        self.weights = averaged
        self.vocab_multi = full_vocab

    def segment(self, sentence: str):
        # Preserve contiguous Hanzi spans and segment each span with Viterbi
        words = []
        for match in re.finditer(r"[\u4e00-\u9fff]+", sentence):
            span = list(match.group(0))
            tags = self.viterbi_decode(span)
            words.extend(bies_to_words(span, tags))
        return words


# ==============================================================================
# 2. CONTEXTUAL LEXICAL, PINYIN & POSITIONAL MORPHEME MODEL
# ==============================================================================

def split_topnote_parts(top_note: str):
    if not top_note:
        return []
    return [p.strip() for p in re.split(r"\s*\+\s*", top_note) if p.strip()]


class LexicalMorphemeModel:
    """
    Learns:
      - Context-sensitive word -> Thai gloss probabilities P(thai | word, prev, next)
      - Context-sensitive word -> Pinyin probabilities P(pinyin | word, prev, next)
      - Compound word -> topNote probabilities P(topNote | word)
      - Positional character morpheme probabilities P(meaning | char, pos_role)
        where pos_role in {'single', 'prefix', 'middle', 'suffix'}
      - Binary top-arrow classifier weights
    """

    def __init__(self):
        self.word_thai_counts = defaultdict(Counter)
        self.ctx_prev_thai = defaultdict(Counter)  # (prev_w, w) -> Counter(thai)
        self.ctx_next_thai = defaultdict(Counter)  # (w, next_w) -> Counter(thai)

        self.word_pinyin_counts = defaultdict(Counter)
        self.ctx_prev_pinyin = defaultdict(Counter)
        self.ctx_next_pinyin = defaultdict(Counter)
        self.char_pinyin_counts = defaultdict(Counter)

        self.word_topnote_counts = defaultdict(Counter)
        self.word_arrow_counts = defaultdict(Counter)  # word -> Counter(bool)

        # Positional character morpheme counts
        self.char_morpheme_pos = defaultdict(Counter)  # (char, role) -> Counter(meaning)
        self.char_morpheme_any = defaultdict(Counter)  # char -> Counter(meaning)

        self.word_freq = Counter()
        self.bigram_freq = Counter()

    def train(self, records):
        for rec in records:
            blocks = rec["blocks"]
            words = [b["hanzi"] for b in blocks]
            for i, b in enumerate(blocks):
                w = b["hanzi"]
                th = b["thai"]
                py = b["pinyin"]
                tn = b["topNote"]
                arr = bool(b["showTopArrow"] and tn)

                prev_w = words[i - 1] if i > 0 else "<BOS>"
                next_w = words[i + 1] if i + 1 < len(words) else "<EOS>"

                self.word_freq[w] += 1
                self.bigram_freq[f"{prev_w}|{w}"] += 1

                if th:
                    self.word_thai_counts[w][th] += 1
                    self.ctx_prev_thai[f"{prev_w}|{w}"][th] += 1
                    self.ctx_next_thai[f"{w}|{next_w}"][th] += 1

                if py:
                    # Normalize capitalization for storage (we apply sentence-start cap at inference)
                    py_norm = py.lower()
                    self.word_pinyin_counts[w][py_norm] += 1
                    self.ctx_prev_pinyin[f"{prev_w}|{w}"][py_norm] += 1
                    self.ctx_next_pinyin[f"{w}|{next_w}"][py_norm] += 1
                    if len(w) == 1:
                        self.char_pinyin_counts[w][py_norm] += 1

                self.word_arrow_counts[w][arr] += 1
                if tn:
                    self.word_topnote_counts[w][tn] += 1

                # Learn character-level positional morphemes
                han_chars = list(clean_hanzi_only(w))
                if len(han_chars) == 1 and th and th != "0":
                    # Single-char word gives strong evidence for 'single' and fallback morpheme
                    self.char_morpheme_pos[f"{han_chars[0]}|single"][th] += 1
                    self.char_morpheme_any[han_chars[0]][th] += 1
                elif len(han_chars) >= 2 and tn:
                    parts = split_topnote_parts(tn)
                    if len(parts) == len(han_chars):
                        for ci, (ch, meaning) in enumerate(zip(han_chars, parts)):
                            if ci == 0:
                                role = "prefix"
                            elif ci == len(han_chars) - 1:
                                role = "suffix"
                            else:
                                role = "middle"
                            # Higher weight (+3) because explicit teacher morpheme alignment is gold
                            self.char_morpheme_pos[f"{ch}|{role}"][meaning] += 3
                            if meaning != "0":
                                self.char_morpheme_any[ch][meaning] += 2

        # Also harvest single-char pinyin from multi-char words when syllable count matches
        for rec in records:
            for b in rec["blocks"]:
                w = clean_hanzi_only(b["hanzi"])
                py = (b["pinyin"] or "").strip().lower()
                if len(w) >= 2 and py:
                    syllables = re.findall(r"[a-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü]+", py)
                    if len(syllables) == len(w):
                        for ch, syl in zip(w, syllables):
                            if ch not in self.char_pinyin_counts:
                                self.char_pinyin_counts[ch][syl] += 1

    def predict_word_thai(self, w, prev_w="<BOS>", next_w="<EOS>"):
        # Context-interpolated scoring
        candidates = set(self.word_thai_counts.get(w, {}).keys())
        if not candidates:
            # Character-level backoff for single or unknown words
            if len(w) == 1:
                if w in PARTICLES:
                    return "0", 0.9
                mc = self.char_morpheme_any.get(w)
                if mc:
                    return mc.most_common(1)[0][0], 0.5
            return None, 0.0

        if len(candidates) == 1:
            only = next(iter(candidates))
            return only, 0.98

        base_c = self.word_thai_counts[w]
        base_tot = sum(base_c.values())
        prev_c = self.ctx_prev_thai.get(f"{prev_w}|{w}", {})
        prev_tot = sum(prev_c.values())
        next_c = self.ctx_next_thai.get(f"{w}|{next_w}", {})
        next_tot = sum(next_c.values())

        best_label = None
        best_score = -1.0
        for cand in candidates:
            p_base = base_c[cand] / base_tot
            p_prev = (prev_c.get(cand, 0) / prev_tot) if prev_tot > 0 else p_base
            p_next = (next_c.get(cand, 0) / next_tot) if next_tot > 0 else p_base
            score = 0.45 * p_base + 0.30 * p_prev + 0.25 * p_next
            if score > best_score:
                best_score = score
                best_label = cand
        return best_label, round(best_score, 3)

    def predict_word_pinyin(self, w, prev_w="<BOS>", next_w="<EOS>", is_first=False):
        candidates = set(self.word_pinyin_counts.get(w, {}).keys())
        if candidates:
            if len(candidates) == 1:
                py = next(iter(candidates))
            else:
                base_c = self.word_pinyin_counts[w]
                base_tot = sum(base_c.values())
                prev_c = self.ctx_prev_pinyin.get(f"{prev_w}|{w}", {})
                prev_tot = sum(prev_c.values())
                next_c = self.ctx_next_pinyin.get(f"{w}|{next_w}", {})
                next_tot = sum(next_c.values())
                best_py, best_s = None, -1.0
                for cand in candidates:
                    p_base = base_c[cand] / base_tot
                    p_prev = (prev_c.get(cand, 0) / prev_tot) if prev_tot > 0 else p_base
                    p_next = (next_c.get(cand, 0) / next_tot) if next_tot > 0 else p_base
                    s = 0.4 * p_base + 0.35 * p_prev + 0.25 * p_next
                    if s > best_s:
                        best_s = s
                        best_py = cand
                py = best_py
        else:
            # Compose character-by-character pinyin from learned character table
            parts = []
            for ch in clean_hanzi_only(w):
                mc = self.char_pinyin_counts.get(ch)
                if mc:
                    parts.append(mc.most_common(1)[0][0])
                else:
                    return None
            py = "".join(parts)

        if is_first and py:
            py = py[0].upper() + py[1:]
        return py

    def predict_morpheme(self, w):
        han_chars = list(clean_hanzi_only(w))
        if len(han_chars) < 2:
            # Check if corpus explicitly annotated a 1-char word with topNote (rare, e.g. 很)
            tn_c = self.word_topnote_counts.get(w)
            arr_c = self.word_arrow_counts.get(w)
            if tn_c and arr_c and arr_c[True] > arr_c[False]:
                return tn_c.most_common(1)[0][0], True
            return "", False

        # Exact learned compound morpheme
        tn_c = self.word_topnote_counts.get(w)
        if tn_c:
            return tn_c.most_common(1)[0][0], True

        # Positional character morpheme composition for UNSEEN compound words
        parts = []
        known_count = 0
        for ci, ch in enumerate(han_chars):
            if ci == 0:
                role = "prefix"
            elif ci == len(han_chars) - 1:
                role = "suffix"
            else:
                role = "middle"

            pos_c = self.char_morpheme_pos.get(f"{ch}|{role}")
            if pos_c:
                parts.append(pos_c.most_common(1)[0][0])
                known_count += 1
            elif role == "suffix" and ch in ("子", "儿"):
                parts.append("0")
                known_count += 1
            elif ch in self.char_morpheme_any:
                parts.append(self.char_morpheme_any[ch].most_common(1)[0][0])
                known_count += 1
            elif ch in PARTICLES:
                parts.append("0")
                known_count += 1
            else:
                parts.append(None)

        if known_count == len(han_chars):
            return " + ".join(parts), True
        return parts, True  # Partial parts list (signals caller which chars are OOV)

    def export_compact(self):
        """Serialize compact learned probability tables for JSON model export."""
        def top_dict(counter_map):
            out = {}
            for k, c in counter_map.items():
                if c:
                    out[k] = c.most_common(1)[0][0]
            return out

        def multi_only_ctx(ctx_map, base_map):
            """Keep context rules ONLY for ambiguous words (keeps model tiny & fast!)."""
            ambiguous = {w for w, c in base_map.items() if len(c) > 1}
            out = {}
            for key, c in ctx_map.items():
                parts = key.split("|")
                if len(parts) == 2 and (parts[0] in ambiguous or parts[1] in ambiguous):
                    out[key] = dict(c)
            return out

        return {
            "wordThaiBase": {w: dict(c) for w, c in self.word_thai_counts.items()},
            "wordThaiPrev": multi_only_ctx(self.ctx_prev_thai, self.word_thai_counts),
            "wordThaiNext": multi_only_ctx(self.ctx_next_thai, self.word_thai_counts),
            "wordPinyinBase": {w: dict(c) for w, c in self.word_pinyin_counts.items()},
            "wordPinyinPrev": multi_only_ctx(self.ctx_prev_pinyin, self.word_pinyin_counts),
            "wordPinyinNext": multi_only_ctx(self.ctx_next_pinyin, self.word_pinyin_counts),
            "charPinyin": top_dict(self.char_pinyin_counts),
            "wordTopNote": top_dict(self.word_topnote_counts),
            "charMorphemePos": top_dict(self.char_morpheme_pos),
            "charMorphemeAny": top_dict(self.char_morpheme_any),
            "wordFreq": dict(self.word_freq),
        }


# ==============================================================================
# 3. 5-FOLD CROSS-VALIDATION EVALUATION
# ==============================================================================

def word_spans(words):
    spans = set()
    pos = 0
    for w in words:
        spans.add((pos, pos + len(w)))
        pos += len(w)
    return spans


def evaluate_5fold(records):
    rng = random.Random(2026)
    shuffled = list(records)
    rng.shuffle(shuffled)

    K = 5
    folds = [shuffled[i::K] for i in range(K)]

    seg_tp = seg_fp = seg_fn = 0
    seg_exact_sent = 0
    total_sents = 0

    thai_correct = thai_total = thai_covered = 0
    py_correct = py_total = py_covered = 0
    arrow_correct = arrow_total = 0
    tn_exact = tn_covered = tn_total = 0

    for fold_idx in range(K):
        val_recs = folds[fold_idx]
        train_recs = [r for j in range(K) if j != fold_idx for r in folds[j]]

        # Train CWS
        train_bies = [words_to_bies([b["hanzi"] for b in r["blocks"]]) for r in train_recs]
        cws = StructuredPerceptronCWS()
        cws.train(train_bies, epochs=18, seed=42 + fold_idx)

        # Train Lexical/Morpheme model
        lex = LexicalMorphemeModel()
        lex.train(train_recs)

        for r in val_recs:
            gold_words = [clean_hanzi_only(b["hanzi"]) for b in r["blocks"] if clean_hanzi_only(b["hanzi"])]
            raw_hanzi = "".join(gold_words)
            if not raw_hanzi:
                continue

            total_sents += 1
            pred_words = cws.segment(raw_hanzi)
            if pred_words == gold_words:
                seg_exact_sent += 1

            g_spans = word_spans(gold_words)
            p_spans = word_spans(pred_words)
            seg_tp += len(g_spans & p_spans)
            seg_fp += len(p_spans - g_spans)
            seg_fn += len(g_spans - p_spans)

            # Evaluate Lexical / Pinyin / Morpheme given gold segmentation
            blocks = r["blocks"]
            w_list = [b["hanzi"] for b in blocks]
            for i, b in enumerate(blocks):
                w = b["hanzi"]
                prev_w = w_list[i - 1] if i > 0 else "<BOS>"
                next_w = w_list[i + 1] if i + 1 < len(w_list) else "<EOS>"

                # Thai gloss
                thai_total += 1
                pred_th, conf = lex.predict_word_thai(w, prev_w, next_w)
                if pred_th is not None:
                    thai_covered += 1
                    if pred_th.strip() == (b["thai"] or "").strip():
                        thai_correct += 1

                # Pinyin
                py_total += 1
                pred_py = lex.predict_word_pinyin(w, prev_w, next_w, is_first=(i == 0))
                if pred_py is not None:
                    py_covered += 1
                    if pred_py.lower().replace(" ", "") == (b["pinyin"] or "").lower().replace(" ", ""):
                        py_correct += 1

                # Arrow & TopNote
                arrow_total += 1
                pred_tn, pred_arr = lex.predict_morpheme(w)
                gold_arr = bool(b["showTopArrow"] and b["topNote"])
                if pred_arr == gold_arr:
                    arrow_correct += 1
                if gold_arr:
                    tn_total += 1
                    if isinstance(pred_tn, str) and pred_tn:
                        tn_covered += 1
                        if pred_tn.replace(" ", "") == b["topNote"].replace(" ", ""):
                            tn_exact += 1

    prec = seg_tp / max(1, seg_tp + seg_fp)
    rec = seg_tp / max(1, seg_tp + seg_fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    return {
        "folds": K,
        "evaluated_sentences": total_sents,
        "segmentation": {
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2),
            "exact_sentence_accuracy": round(seg_exact_sent / max(1, total_sents) * 100, 2),
        },
        "thai_gloss": {
            "coverage_pct": round(thai_covered / max(1, thai_total) * 100, 2),
            "accuracy_on_covered_pct": round(thai_correct / max(1, thai_covered) * 100, 2),
            "overall_accuracy_pct": round(thai_correct / max(1, thai_total) * 100, 2),
        },
        "pinyin": {
            "coverage_pct": round(py_covered / max(1, py_total) * 100, 2),
            "accuracy_on_covered_pct": round(py_correct / max(1, py_covered) * 100, 2),
            "overall_accuracy_pct": round(py_correct / max(1, py_total) * 100, 2),
        },
        "morpheme_topnote": {
            "arrow_classification_accuracy_pct": round(arrow_correct / max(1, arrow_total) * 100, 2),
            "full_morpheme_coverage_pct": round(tn_covered / max(1, tn_total) * 100, 2),
            "exact_morpheme_match_on_covered_pct": round(tn_exact / max(1, tn_covered) * 100, 2),
        },
    }


def build_llm_jsonl(records):
    system_prompt = (
        "คุณคือผู้เชี่ยวชาญการวิเคราะห์โครงสร้างประโยคภาษาจีน (HSK Sentence Breakdown) "
        "สำหรับผู้เรียนคนไทย จงตัดคำภาษาจีน แปลความหมายรายคำ (thai) ระบุพินอิน (pinyin) "
        "และถอดรากศัพท์แบบตัวต่อตัวคั่นด้วย ' + ' (topNote, showTopArrow) สำหรับคำตั้งแต่ 2 ตัวอักษรขึ้นไป "
        "(หากเป็นคำช่วยไร้ความหมายตรงตัวหรือลงท้าย 子/儿 ให้ใช้ '0') พร้อมคำแปลประโยคเต็มภาษาไทยและอังกฤษ ตอบเป็น JSON เท่านั้น"
    )
    lines = []
    for r in records:
        user_msg = f"วิเคราะห์ประโยคภาษาจีนต่อไปนี้:\n{r['sentence']['hanzi']}"
        assistant_obj = {
            "sentence": {
                "hanzi": r["sentence"]["hanzi"],
                "pinyin": r["sentence"]["pinyin"],
                "english": r["sentence"]["english"],
                "thai": r["sentence"]["thai"],
            },
            "blocks": r["blocks"],
        }
        lines.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": json.dumps(assistant_obj, ensure_ascii=False)},
                    ]
                },
                ensure_ascii=False,
            )
        )
    return lines


def main():
    print("=" * 72)
    print("  HSK 300 v3 — Chinese Sentence Breakdown Model Training Pipeline")
    print("=" * 72)

    # 1. Extract all data from HSK 300 ประโยค 3
    hsk300, all_records = load_all_hsk3_data()
    total_tokens = sum(len(r["blocks"]) for r in all_records)
    total_morphemes = sum(1 for r in all_records for b in r["blocks"] if b["topNote"])
    print(f"[1/5] Extracted {len(hsk300)} Week1-15 sentences + {len(all_records) - len(hsk300)} extra = {len(all_records)} total sentences")
    print(f"      Total word blocks: {total_tokens} | Annotated morpheme blocks: {total_morphemes}")

    # 2. 5-Fold Cross-Validation Evaluation
    print("[2/5] Running 5-fold Cross-Validation (unseen sentences per fold)...")
    cv_metrics = evaluate_5fold(all_records)
    print(f"      CWS Segmentation F1      : {cv_metrics['segmentation']['f1']}% (P={cv_metrics['segmentation']['precision']}%, R={cv_metrics['segmentation']['recall']}%, Exact Sent={cv_metrics['segmentation']['exact_sentence_accuracy']}%)")
    print(f"      Thai Gloss Accuracy      : {cv_metrics['thai_gloss']['accuracy_on_covered_pct']}% on covered ({cv_metrics['thai_gloss']['coverage_pct']}% coverage)")
    print(f"      Pinyin Accuracy          : {cv_metrics['pinyin']['accuracy_on_covered_pct']}% on covered ({cv_metrics['pinyin']['coverage_pct']}% coverage)")
    print(f"      Top-Arrow Classifier Acc : {cv_metrics['morpheme_topnote']['arrow_classification_accuracy_pct']}%")
    print(f"      Morpheme Coverage/Exact  : {cv_metrics['morpheme_topnote']['full_morpheme_coverage_pct']}% coverage, {cv_metrics['morpheme_topnote']['exact_morpheme_match_on_covered_pct']}% exact match")

    # 3. Train FINAL Production Model on 100% of HSK 300 ประโยค 3
    print("[3/5] Training FINAL production model on 100% of data...")
    full_bies = [words_to_bies([b["hanzi"] for b in r["blocks"]]) for r in all_records]
    cws_final = StructuredPerceptronCWS()
    cws_final.train(full_bies, epochs=25, seed=2026)

    lex_final = LexicalMorphemeModel()
    lex_final.train(all_records)

    # Check training fit accuracy
    train_exact = 0
    for r in all_records:
        gold = [clean_hanzi_only(b["hanzi"]) for b in r["blocks"] if clean_hanzi_only(b["hanzi"])]
        if cws_final.segment("".join(gold)) == gold:
            train_exact += 1
    train_fit_acc = round(train_exact / len(all_records) * 100, 2)
    print(f"      Final Model Weights      : {len(cws_final.weights)} perceptron features, {len(cws_final.vocab_multi)} multi-char vocab")
    print(f"      Training Set Exact Match : {train_exact}/{len(all_records)} ({train_fit_acc}%)")

    # Build ground-truth lookup map
    ground_truth = {}
    for r in all_records:
        c = clean_hanzi_only(r["sentence"]["hanzi"])
        if c:
            ground_truth[c] = {
                "hanzi": r["sentence"]["hanzi"],
                "pinyin": r["sentence"]["pinyin"],
                "english": r["sentence"]["english"],
                "thai": r["sentence"]["thai"],
                "blocks": r["blocks"],
            }

    lex_compact = lex_final.export_compact()

    model_artifact = {
        "modelName": "hsk300-v3-chinese-breakdown-model",
        "version": "3.0.0",
        "architecture": {
            "segmentation": "Averaged Structured Perceptron + Exact Viterbi Decoder (BIES)",
            "gloss_disambiguation": "Context-Interpolated Trigram/Bigram/Unigram Lexical Model",
            "pinyin_prediction": "Context-Aware Pinyin Disambiguator + Character Backoff",
            "morpheme_breakdown": "Compound Memory + Positional Character Morpheme Composer",
        },
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "sourceDataset": "HSK 300 ประโยค 3 (Week 1-15 + ที่แปะ 300 ประโยค2)",
        "stats": {
            "totalSentences": len(all_records),
            "totalTokens": total_tokens,
            "uniqueWords": len(lex_final.word_freq),
            "uniqueMultiCharWords": len(cws_final.vocab_multi),
            "uniqueMorphemeCompounds": len(lex_compact["wordTopNote"]),
            "uniqueCharMorphemes": len(lex_compact["charMorphemeAny"]),
            "uniqueCharPinyin": len(lex_compact["charPinyin"]),
            "perceptronFeatures": len(cws_final.weights),
            "trainingExactSentenceAccPct": train_fit_acc,
        },
        "crossValidation5Fold": cv_metrics,
        "cws": {
            "tags": TAGS,
            "vocabMulti": sorted(cws_final.vocab_multi),
            "weights": cws_final.weights,
        },
        "lexical": lex_compact,
        "groundTruth": ground_truth,
    }

    # 4. Save model artifacts & updated app data files
    print("[4/5] Exporting model artifacts & updating chinese-app datasets...")
    for d in (MODEL_OUT_DIR, MIRROR_OUT_DIR, APP_DATA_DIR, AI_TRAIN_DIR):
        os.makedirs(d, exist_ok=True)

    # Save main model JSON to ml-model, mirror dir, and src/data
    for out_path in (
        os.path.join(MODEL_OUT_DIR, "chinese_parser_model.json"),
        os.path.join(MIRROR_OUT_DIR, "chinese_parser_model.json"),
        os.path.join(APP_DATA_DIR, "chinese_parser_model.json"),
    ):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(model_artifact, f, ensure_ascii=False, separators=(",", ":"))
        size_kb = os.path.getsize(out_path) / 1024
        print(f"      Saved {out_path} ({size_kb:.1f} KB)")

    # Save updated hsk300.json (clean 300 sentences for Week 1-15 library UI)
    hsk300_clean = [
        {
            "id": r["id"],
            "week": r["week"],
            "num": r["num"],
            "sentence": r["sentence"],
            "blocks": r["blocks"],
        }
        for r in hsk300
    ]
    with open(os.path.join(APP_DATA_DIR, "hsk300.json"), "w", encoding="utf-8") as f:
        json.dump(hsk300_clean, f, ensure_ascii=False, indent=2)

    # Save updated flat dictionaries for backward compatibility
    with open(os.path.join(APP_DATA_DIR, "morphemeDict.json"), "w", encoding="utf-8") as f:
        json.dump(lex_compact["wordTopNote"], f, ensure_ascii=False, indent=2)
    with open(os.path.join(APP_DATA_DIR, "charDict.json"), "w", encoding="utf-8") as f:
        json.dump(lex_compact["charMorphemeAny"], f, ensure_ascii=False, indent=2)
    with open(os.path.join(APP_DATA_DIR, "pinyinDict.json"), "w", encoding="utf-8") as f:
        flat_py = {w: max(c.items(), key=lambda x: x[1])[0] for w, c in lex_compact["wordPinyinBase"].items()}
        json.dump(flat_py, f, ensure_ascii=False, indent=2)
    with open(os.path.join(APP_DATA_DIR, "wordThaiDict.json"), "w", encoding="utf-8") as f:
        flat_th = {w: max(c.items(), key=lambda x: x[1])[0] for w, c in lex_compact["wordThaiBase"].items()}
        json.dump(flat_th, f, ensure_ascii=False, indent=2)

    # Export LLM fine-tuning datasets (full + 90/10 train/val split)
    jsonl_lines = build_llm_jsonl(all_records)
    rng = random.Random(2026)
    shuffled_lines = list(jsonl_lines)
    rng.shuffle(shuffled_lines)
    split_idx = int(len(shuffled_lines) * 0.9)
    train_lines = shuffled_lines[:split_idx]
    val_lines = shuffled_lines[split_idx:]

    for target_dir in (MODEL_OUT_DIR, MIRROR_OUT_DIR):
        with open(os.path.join(target_dir, "dataset_all.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(jsonl_lines) + "\n")
        with open(os.path.join(target_dir, "train.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(train_lines) + "\n")
        with open(os.path.join(target_dir, "val.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(val_lines) + "\n")
        with open(os.path.join(target_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "modelName": model_artifact["modelName"],
                    "version": model_artifact["version"],
                    "trainedAt": model_artifact["trainedAt"],
                    "stats": model_artifact["stats"],
                    "crossValidation5Fold": cv_metrics,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    with open(os.path.join(AI_TRAIN_DIR, "dataset.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(jsonl_lines) + "\n")

    print("[5/5] Training & export completed successfully!")


if __name__ == "__main__":
    main()
