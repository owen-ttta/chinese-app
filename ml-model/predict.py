#!/usr/bin/env python3
"""
Standalone Inference Engine for HSK 300 v3 Chinese Sentence Breakdown Model
===========================================================================
Zero external dependencies (Python standard library only).

Usage (CLI):
  python3 predict.py "我想去北京看电影。"
  python3 predict.py --json "桌子上有一台新电脑。" "食物在冰箱里。"

Usage (Python module):
  from predict import ChineseBreakdownModel
  model = ChineseBreakdownModel()
  result = model.predict("我想去北京看电影。")
"""

import json
import os
import re
import sys

HAN_RE = re.compile(r"[\u4e00-\u9fff]")

TAGS = ["B", "I", "E", "S"]
TAG_TO_IDX = {t: i for i, t in enumerate(TAGS)}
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


def clean_hanzi(text: str) -> str:
    return "".join(HAN_RE.findall(text or ""))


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


def extract_char_features(chars, i, vocab_multi):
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


class ChineseBreakdownModel:
    """Offline Trained Chinese Sentence Breakdown Model (Viterbi CWS + Lexical/Morpheme)."""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chinese_parser_model.json")
        with open(model_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.weights = self.data["cws"]["weights"]
        self.vocab_multi = set(self.data["cws"]["vocabMulti"])
        self.lex = self.data["lexical"]
        self.ground_truth = self.data["groundTruth"]

    def _score_emission(self, feats, tag):
        w = self.weights
        s = 0.0
        prefix = f"{tag}|"
        for f in feats:
            val = w.get(prefix + f)
            if val:
                s += val
        return s

    def segment(self, sentence: str):
        words = []
        NEG_INF = -1e18
        w = self.weights

        for match in re.finditer(r"[\u4e00-\u9fff]+", sentence or ""):
            chars = list(match.group(0))
            n = len(chars)
            if n == 1:
                words.append(chars[0])
                continue

            all_feats = [extract_char_features(chars, i, self.vocab_multi) for i in range(n)]
            dp = [[NEG_INF] * 4 for _ in range(n)]
            bp = [[-1] * 4 for _ in range(n)]

            for t in ("B", "S"):
                ti = TAG_TO_IDX[t]
                dp[0][ti] = w.get(f"T|START|{t}", 0.0) + self._score_emission(all_feats[0], t)

            for i in range(1, n):
                fi = all_feats[i]
                for curr_t in TAGS:
                    ci = TAG_TO_IDX[curr_t]
                    emit = self._score_emission(fi, curr_t)
                    best_s, best_p = NEG_INF, -1
                    for prev_t in TAGS:
                        if (prev_t, curr_t) not in VALID_TRANSITIONS:
                            continue
                        pi = TAG_TO_IDX[prev_t]
                        if dp[i - 1][pi] <= NEG_INF / 2:
                            continue
                        cand = dp[i - 1][pi] + w.get(f"T|{prev_t}|{curr_t}", 0.0) + emit
                        if cand > best_s:
                            best_s, best_p = cand, pi
                    dp[i][ci] = best_s
                    bp[i][ci] = best_p

            best_last, best_total = TAG_TO_IDX["S"], NEG_INF
            for t in ("E", "S"):
                ti = TAG_TO_IDX[t]
                cand = dp[n - 1][ti] + w.get(f"T|{t}|END", 0.0)
                if cand > best_total:
                    best_total, best_last = cand, ti

            path = [0] * n
            path[n - 1] = best_last
            for i in range(n - 1, 0, -1):
                path[i - 1] = bp[i][path[i]]
                if path[i - 1] < 0:
                    path[i - 1] = TAG_TO_IDX["S"]

            words.extend(bies_to_words(chars, [TAGS[idx] for idx in path]))
        return words

    def _pick_contextual(self, word, prev_w, next_w, base_map, prev_map, next_map):
        base_c = base_map.get(word)
        if not base_c:
            return None
        if len(base_c) == 1:
            return next(iter(base_c.keys()))

        base_tot = sum(base_c.values())
        prev_c = prev_map.get(f"{prev_w}|{word}", {})
        prev_tot = sum(prev_c.values())
        next_c = next_map.get(f"{word}|{next_w}", {})
        next_tot = sum(next_c.values())

        best_k, best_s = None, -1.0
        for cand, cnt in base_c.items():
            p_base = cnt / base_tot
            p_prev = (prev_c.get(cand, 0) / prev_tot) if prev_tot > 0 else p_base
            p_next = (next_c.get(cand, 0) / next_tot) if next_tot > 0 else p_base
            s = 0.45 * p_base + 0.30 * p_prev + 0.25 * p_next
            if s > best_s:
                best_s, best_k = s, cand
        return best_k

    def predict(self, sentence: str, use_ground_truth=True):
        clean = clean_hanzi(sentence)
        if use_ground_truth and clean in self.ground_truth:
            gt = self.ground_truth[clean]
            return {
                "source": "model_ground_truth",
                "hanzi": gt["hanzi"],
                "pinyin": gt["pinyin"],
                "english": gt["english"],
                "thai": gt["thai"],
                "blocks": gt["blocks"],
            }

        words = self.segment(sentence)
        blocks = []
        for i, w in enumerate(words):
            prev_w = words[i - 1] if i > 0 else "<BOS>"
            next_w = words[i + 1] if i + 1 < len(words) else "<EOS>"

            # Thai gloss
            thai = self._pick_contextual(
                w, prev_w, next_w,
                self.lex["wordThaiBase"], self.lex["wordThaiPrev"], self.lex["wordThaiNext"]
            )
            if thai is None:
                if len(w) == 1 and w in PARTICLES:
                    thai = "0"
                elif len(w) == 1:
                    thai = self.lex["charMorphemeAny"].get(w, "")
                else:
                    thai = ""

            # Pinyin
            py = self._pick_contextual(
                w, prev_w, next_w,
                self.lex["wordPinyinBase"], self.lex["wordPinyinPrev"], self.lex["wordPinyinNext"]
            )
            if py is None:
                char_pys = [self.lex["charPinyin"].get(ch, "") for ch in w]
                py = "".join(char_pys) if all(char_pys) else ""
            if i == 0 and py:
                py = py[0].upper() + py[1:]

            # Morpheme breakdown (topNote & showTopArrow)
            top_note = ""
            show_arrow = False
            if len(w) >= 2:
                if w in self.lex["wordTopNote"]:
                    top_note = self.lex["wordTopNote"][w]
                    show_arrow = True
                else:
                    parts = []
                    for ci, ch in enumerate(w):
                        role = "prefix" if ci == 0 else ("suffix" if ci == len(w) - 1 else "middle")
                        m = (
                            self.lex["charMorphemePos"].get(f"{ch}|{role}")
                            or ("0" if role == "suffix" and ch in ("子", "儿") else None)
                            or self.lex["charMorphemeAny"].get(ch)
                            or ("0" if ch in PARTICLES else "?")
                        )
                        parts.append(m)
                    top_note = " + ".join(parts)
                    show_arrow = True
            elif w in self.lex["wordTopNote"]:
                top_note = self.lex["wordTopNote"][w]
                show_arrow = True

            blocks.append({
                "hanzi": w,
                "pinyin": py,
                "thai": thai,
                "topNote": top_note,
                "showTopArrow": show_arrow,
            })

        full_py = " ".join(b["pinyin"] for b in blocks if b["pinyin"])
        if full_py and sentence.strip().endswith(("。", ".")):
            full_py += "."
        elif full_py and sentence.strip().endswith(("？", "?")):
            full_py += "?"

        return {
            "source": "trained_nlp_model",
            "hanzi": sentence,
            "pinyin": full_py,
            "english": "",
            "thai": " ".join(b["thai"] for b in blocks if b["thai"] and b["thai"] != "0"),
            "blocks": blocks,
        }


def main():
    args = sys.argv[1:]
    as_json = "--json" in args
    no_gt = "--no-gt" in args
    sentences = [a for a in args if not a.startswith("--")]
    if not sentences:
        print("Usage: python3 predict.py [--json] [--no-gt] \"Chinese sentence\"")
        sys.exit(1)

    model = ChineseBreakdownModel()
    results = [model.predict(s, use_ground_truth=not no_gt) for s in sentences]
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for res in results:
            print(f"\nSentence: {res['hanzi']}  [{res['source']}]")
            print(f"Pinyin  : {res['pinyin']}")
            print(f"Thai    : {res['thai']}")
            if res["english"]:
                print(f"English : {res['english']}")
            print("Blocks  :")
            for b in res["blocks"]:
                note = f"  [รากศัพท์: {b['topNote']}]" if b["showTopArrow"] else ""
                print(f"  {b['hanzi']:6s} ({b['pinyin']:12s}) -> {b['thai']}{note}")


if __name__ == "__main__":
    main()
