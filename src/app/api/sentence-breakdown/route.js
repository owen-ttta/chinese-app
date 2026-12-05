import { NextResponse } from "next/server";
import hsk300 from "@/data/hsk300.json";
import charDict from "@/data/charDict.json";
import pinyinDict from "@/data/pinyinDict.json";
import wordThaiDict from "@/data/wordThaiDict.json";
import { SYSTEM_PROMPT } from "@/data/aiPrompt";
import {
  MODEL_METADATA,
  lookupGroundTruth,
  segmentWithTrainedModel,
  predictWordThai,
  predictWordPinyin,
  predictMorphemeBreakdown,
} from "@/lib/chineseParserModel";

const MAX_SENTENCES = 100;
const MAX_SENTENCE_LENGTH = 500;
const NO_DIRECT_MEANING_WORDS = new Set([
  "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "嘛", "么"
]);

// In-memory translation cache (survives across requests in the Node process)
const translationCache = new Map();

let lastRequestTime = 0;
const MIN_REQUEST_INTERVAL_MS = 60; // Safe spacing between Google Translate calls

const safeTranslate = async (text, to, includeRomanization = false) => {
  if (!text || !text.trim()) return { translatedText: "", pinyin: "" };

  const cacheKey = `${text}:${to}:${includeRomanization}`;
  if (translationCache.has(cacheKey)) {
    return translationCache.get(cacheKey);
  }

  // Throttle requests
  const now = Date.now();
  const timeSinceLast = now - lastRequestTime;
  if (timeSinceLast < MIN_REQUEST_INTERVAL_MS) {
    await new Promise((resolve) => setTimeout(resolve, MIN_REQUEST_INTERVAL_MS - timeSinceLast));
  }
  lastRequestTime = Date.now();

  try {
    // Primary: Google Translate with client=at (unblocked, returns both translation & pinyin)
    const params = new URLSearchParams({
      client: "at",
      sl: "zh-CN",
      tl: to,
      dt: "t",
      q: text
    });
    if (includeRomanization) params.append("dt", "rm");

    const response = await fetch(
      `https://translate.googleapis.com/translate_a/single?${params.toString()}`,
      {
        headers: {
          "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)"
        }
      }
    );

    if (response.ok) {
      const data = await response.json();
      const segments = Array.isArray(data?.[0]) ? data[0] : [];
      const translatedText = segments
        .filter((s) => s && typeof s[0] === "string")
        .map((s) => s[0])
        .join("")
        .trim();

      let pinyin = "";
      for (const seg of segments) {
        if (seg && typeof seg[3] === "string" && seg[3].trim()) {
          pinyin = seg[3].trim();
          break;
        }
      }

      const result = {
        translatedText: translatedText || wordThaiDict[text] || text,
        pinyin: pinyin || pinyinDict[text] || ""
      };
      translationCache.set(cacheKey, result);
      return result;
    }

    // Secondary fallback: clients5 endpoint
    const fallbackUrl = `https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl=zh-CN&tl=${to}&q=${encodeURIComponent(text)}`;
    const fbResponse = await fetch(fallbackUrl, {
      headers: {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko)"
      }
    });

    if (fbResponse.ok) {
      const fbData = await fbResponse.json();
      const translatedText = Array.isArray(fbData) ? fbData[0] : String(fbData || "");
      const result = {
        translatedText: translatedText || wordThaiDict[text] || text,
        pinyin: pinyinDict[text] || ""
      };
      translationCache.set(cacheKey, result);
      return result;
    }

    return {
      translatedText: wordThaiDict[text] || charDict[text] || text,
      pinyin: pinyinDict[text] || ""
    };
  } catch (err) {
    console.warn(`Translation error for "${text}":`, err.message);
    return {
      translatedText: wordThaiDict[text] || charDict[text] || text,
      pinyin: pinyinDict[text] || ""
    };
  }
};

const mapWithConcurrency = async (values, limit, mapper) => {
  const results = new Array(values.length);
  let nextIndex = 0;

  const worker = async () => {
    while (nextIndex < values.length) {
      const index = nextIndex;
      nextIndex += 1;
      results[index] = await mapper(values[index], index);
    }
  };

  await Promise.all(
    Array.from({ length: Math.min(limit, values.length) }, () => worker())
  );
  return results;
};

/**
 * Primary Analyzer powered by the trained HSK 300 v3 NLP Model:
 *   1. Exact ground truth lookup (306 curated HSK v3 sentences)
 *   2. Trained Averaged Structured Perceptron + Viterbi Decoder for Word Segmentation
 *   3. Context-Aware Thai Gloss & Pinyin Disambiguator
 *   4. Positional Morpheme Composer (`topNote` & `showTopArrow`)
 *   5. Translation API fallback ONLY for OOV words / full-sentence English & Thai
 */
const analyzeSentenceWithModel = async (sentence) => {
  const matched = lookupGroundTruth(sentence);
  if (matched) {
    return {
      hanzi: matched.hanzi,
      pinyin: matched.pinyin,
      thai: matched.thai,
      english: matched.english,
      blocks: matched.blocks,
    };
  }

  const words = segmentWithTrainedModel(sentence);
  if (words.length === 0) throw new Error("No Chinese words found");

  const resolveMorpheme = async (word) => {
    const pred = predictMorphemeBreakdown(word);
    if (!pred.parts) {
      return { topNote: pred.topNote, showTopArrow: pred.showTopArrow };
    }
    // Fill only the OOV characters via translation fallback
    const chars = Array.from(word.replace(/[^\p{Script=Han}]/gu, ""));
    const filled = [];
    for (let i = 0; i < pred.parts.length; i += 1) {
      if (pred.parts[i] !== null) {
        filled.push(pred.parts[i]);
      } else {
        const ch = chars[i];
        const res = await safeTranslate(ch, "th");
        filled.push(res.translatedText && res.translatedText !== ch ? res.translatedText : "0");
      }
    }
    return {
      topNote: filled.join(" + "),
      showTopArrow: true,
    };
  };

  const [thaiSentence, englishSentence, wordDetails] = await Promise.all([
    safeTranslate(sentence, "th", true),
    safeTranslate(sentence, "en"),
    mapWithConcurrency(words, 4, async (word, idx) => {
      const prevW = idx > 0 ? words[idx - 1] : "<BOS>";
      const nextW = idx + 1 < words.length ? words[idx + 1] : "<EOS>";

      const modelThai = predictWordThai(word, prevW, nextW);
      const modelPinyin = predictWordPinyin(word, prevW, nextW, idx === 0);

      const [fallbackResult, morpheme] = await Promise.all([
        modelThai && modelPinyin
          ? Promise.resolve({ translatedText: modelThai, pinyin: modelPinyin })
          : safeTranslate(word, "th", true),
        resolveMorpheme(word),
      ]);

      const finalThai =
        modelThai ||
        (!NO_DIRECT_MEANING_WORDS.has(word) &&
        fallbackResult.translatedText &&
        fallbackResult.translatedText !== word
          ? fallbackResult.translatedText
          : "0");

      let finalPinyin = modelPinyin || fallbackResult.pinyin || "";
      if (idx === 0 && finalPinyin) {
        finalPinyin = finalPinyin.charAt(0).toUpperCase() + finalPinyin.slice(1);
      }

      return {
        hanzi: word,
        pinyin: finalPinyin,
        thai: finalThai,
        ...morpheme,
      };
    }),
  ]);

  const fallbackFullPinyin = wordDetails
    .map((b) => b.pinyin)
    .filter(Boolean)
    .join(" ");

  return {
    hanzi: sentence,
    pinyin: thaiSentence.pinyin || fallbackFullPinyin,
    thai: thaiSentence.translatedText || "",
    english: englishSentence.translatedText || "",
    blocks: wordDetails,
  };
};

const analyzeWithGemini = async (sentences, apiKey) => {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${apiKey}`;
  const prompt = `${SYSTEM_PROMPT}\n\nกรุณาวิเคราะห์ประโยคต่อไปนี้:\n${sentences.map((s, idx) => `${idx + 1}. ${s}`).join("\n")}`;

  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: [{ role: "user", parts: [{ text: prompt }] }],
      generationConfig: {
        responseMimeType: "application/json",
        temperature: 0.1
      }
    })
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Gemini API error: ${response.status} - ${errorText}`);
  }

  const data = await response.json();
  const textOutput = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!textOutput) throw new Error("Empty response from Gemini");

  const parsed = JSON.parse(textOutput);
  if (Array.isArray(parsed?.results)) {
    return parsed.results.map((item) => ({
      hanzi: item.sentence?.hanzi || "",
      pinyin: item.sentence?.pinyin || "",
      thai: item.sentence?.thai || "",
      english: item.sentence?.english || "",
      blocks: Array.isArray(item.blocks) ? item.blocks : []
    }));
  }
  throw new Error("Invalid format from Gemini response");
};

// GET handler: retrieve HSK 300 sentences, search, or inspect trained model metadata
export async function GET(request) {
  try {
    const { searchParams } = new URL(request.url);
    const info = searchParams.get("info");
    const week = searchParams.get("week");
    const q = searchParams.get("q")?.toLowerCase();
    const num = searchParams.get("num");

    if (info === "model") {
      return NextResponse.json({ model: MODEL_METADATA });
    }

    if (num) {
      const item = hsk300.find((s) => s.num === parseInt(num, 10));
      if (!item) return NextResponse.json({ error: "Sentence not found" }, { status: 404 });
      return NextResponse.json({ item });
    }

    if (week) {
      const weekNum = parseInt(week, 10);
      const items = hsk300.filter((s) => s.week === weekNum);
      return NextResponse.json({ week: weekNum, total: items.length, items });
    }

    if (q) {
      const matches = hsk300.filter((s) =>
        (s.sentence.hanzi && s.sentence.hanzi.includes(q)) ||
        (s.sentence.pinyin && s.sentence.pinyin.toLowerCase().includes(q)) ||
        (s.sentence.thai && s.sentence.thai.includes(q)) ||
        (s.sentence.english && s.sentence.english.toLowerCase().includes(q))
      ).slice(0, 50);
      return NextResponse.json({ total: matches.length, items: matches });
    }

    const weeksSummary = Array.from({ length: 15 }, (_, i) => {
      const w = i + 1;
      const count = hsk300.filter((s) => s.week === w).length;
      return { week: w, count, start: (w - 1) * 20 + 1, end: w * 20 };
    });

    return NextResponse.json({
      totalSentences: hsk300.length,
      weeks: weeksSummary,
      model: MODEL_METADATA,
    });
  } catch (error) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

// POST handler: analyze sentences via Trained NLP Model or Gemini AI
export async function POST(request) {
  try {
    const body = await request.json();
    const sentences = Array.isArray(body?.sentences)
      ? body.sentences.map((value) => String(value).trim()).filter(Boolean)
      : [];

    if (sentences.length === 0) {
      return NextResponse.json({ error: "กรุณาใส่ประโยคภาษาจีน" }, { status: 400 });
    }
    if (sentences.length > MAX_SENTENCES) {
      return NextResponse.json(
        { error: `วิเคราะห์ได้สูงสุด ${MAX_SENTENCES} ประโยคต่อครั้ง` },
        { status: 400 }
      );
    }
    if (sentences.some((sentence) => sentence.length > MAX_SENTENCE_LENGTH)) {
      return NextResponse.json(
        { error: `แต่ละประโยคต้องไม่เกิน ${MAX_SENTENCE_LENGTH} ตัวอักษร` },
        { status: 400 }
      );
    }
    if (sentences.some((sentence) => !/[\p{Script=Han}]/u.test(sentence))) {
      return NextResponse.json(
        { error: "พบข้อความที่ไม่มีตัวอักษรจีน กรุณาใส่ภาษาจีนเท่านั้น" },
        { status: 400 }
      );
    }

    // Check API Key for AI mode
    const apiKey = body?.apiKey || request.headers.get("x-gemini-key") || process.env.GEMINI_API_KEY;
    const preferAI = body?.mode === "ai" || Boolean(apiKey);

    if (preferAI && apiKey) {
      try {
        const aiResults = await analyzeWithGemini(sentences, apiKey);
        return NextResponse.json({ results: aiResults, source: "ai" });
      } catch (aiError) {
        console.warn("AI analysis failed, falling back to trained NLP model:", aiError.message);
      }
    }

    // Primary: Trained HSK 300 v3 NLP Model (Viterbi CWS + Context Gloss/Pinyin + Positional Morphemes)
    const results = await mapWithConcurrency(sentences, 2, (sent) =>
      analyzeSentenceWithModel(sent)
    );
    return NextResponse.json({
      results,
      source: "trained-model-v3",
      modelVersion: MODEL_METADATA.version,
    });
  } catch (error) {
    console.error("Sentence breakdown error:", error);
    return NextResponse.json(
      { error: "วิเคราะห์ประโยคไม่สำเร็จ กรุณาลองใหม่อีกครั้ง" },
      { status: 500 }
    );
  }
}
