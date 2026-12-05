import { NextResponse } from "next/server";
import hsk300 from "@/data/hsk300.json";
import morphemeDict from "@/data/morphemeDict.json";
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
const LEARNING_BOUNDARY_CHARS = new Set(
  Array.from("我你他她它爱好很是的地得有在不没吗呢吧啊呀嘛么了着过去来想要会能给把被和也都")
);
const PRESERVED_WORDS = new Set([
  "没有", "我们", "你们", "他们", "她们", "它们", "喜欢", "可以", "因为",
  "所以", "但是", "还是", "已经", "正在", "知道", "觉得"
]);

const AVAILABLE_MODELS = [
  {
    id: "hsk-v3",
    name: "HSK Model v3.0 (Trained NLP + Hybrid)",
    version: "3.0.0",
    recommended: true,
    requiresApiKey: false,
    description: "โมเดลที่เทรนจาก HSK 300 ประโยค 3 (306 ข้อ) — Viterbi CWS F1 88.0% + รากศัพท์อัตโนมัติ + แปลประโยคเต็ม",
  },
  {
    id: "hsk-v3-offline",
    name: "HSK Model v3.0 (Offline 100%)",
    version: "3.0.0-offline",
    recommended: false,
    requiresApiKey: false,
    description: "รันโมเดล v3 แบบ Offline ล้วน (< 1ms/ประโยค) ไม่เรียก API ภายนอก ไม่ติด Rate Limit",
  },
  {
    id: "hsk-v2-legacy",
    name: "Smart Dictionary v2.0 (รุ่นเดิม)",
    version: "2.0.0",
    recommended: false,
    requiresApiKey: false,
    description: "ใช้ตัวตัดคำ Intl.Segmenter + พจนานุกรม HSK รุ่นก่อนหน้า (สำหรับเปรียบเทียบ)",
  },
  {
    id: "gemini-2.0-flash",
    name: "AI Gemini 2.0 Flash (Google AI)",
    version: "gemini-2.0-flash",
    recommended: false,
    requiresApiKey: true,
    description: "วิเคราะห์ประโยคด้วย Google Gemini 2.0 Flash + System Prompt",
  },
  {
    id: "gemini-2.5-flash",
    name: "AI Gemini 2.5 Flash (Google AI)",
    version: "gemini-2.5-flash",
    recommended: false,
    requiresApiKey: true,
    description: "วิเคราะห์ประโยคด้วย Google Gemini 2.5 Flash รุ่นล่าสุด",
  },
];

// In-memory translation cache (survives across requests in the Node process)
const translationCache = new Map();

let lastRequestTime = 0;
const MIN_REQUEST_INTERVAL_MS = 60;

const safeTranslate = async (text, to, includeRomanization = false) => {
  if (!text || !text.trim()) return { translatedText: "", pinyin: "" };

  const cacheKey = `${text}:${to}:${includeRomanization}`;
  if (translationCache.has(cacheKey)) {
    return translationCache.get(cacheKey);
  }

  const now = Date.now();
  const timeSinceLast = now - lastRequestTime;
  if (timeSinceLast < MIN_REQUEST_INTERVAL_MS) {
    await new Promise((resolve) => setTimeout(resolve, MIN_REQUEST_INTERVAL_MS - timeSinceLast));
  }
  lastRequestTime = Date.now();

  try {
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
 * Model v3.0 — Pure Offline Mode (zero external network calls)
 */
const analyzeSentenceModelV3Offline = (sentence) => {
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

  const blocks = words.map((word, idx) => {
    const prevW = idx > 0 ? words[idx - 1] : "<BOS>";
    const nextW = idx + 1 < words.length ? words[idx + 1] : "<EOS>";
    const thai = predictWordThai(word, prevW, nextW) || (NO_DIRECT_MEANING_WORDS.has(word) ? "0" : "");
    const pinyin = predictWordPinyin(word, prevW, nextW, idx === 0) || "";
    const morph = predictMorphemeBreakdown(word);
    const topNote = morph.parts
      ? morph.parts.map((p) => (p !== null ? p : "?")).join(" + ")
      : morph.topNote;

    return {
      hanzi: word,
      pinyin,
      thai: thai || "0",
      topNote,
      showTopArrow: morph.showTopArrow,
    };
  });

  const fullPinyin = blocks.map((b) => b.pinyin).filter(Boolean).join(" ");
  const fullThai = blocks.map((b) => b.thai).filter((t) => t && t !== "0").join(" ");

  return {
    hanzi: sentence,
    pinyin: fullPinyin,
    thai: fullThai,
    english: "",
    blocks,
  };
};

/**
 * Model v3.0 — Trained NLP + Hybrid Fallback
 */
const analyzeSentenceWithModelV3 = async (sentence) => {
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

/**
 * Legacy Smart v2.0 — Intl.Segmenter + Flat HSK Dictionary
 */
const segmentChineseLegacyV2 = (sentence) => {
  const segmenter = new Intl.Segmenter("zh-CN", { granularity: "word" });
  return [...segmenter.segment(sentence)]
    .filter((part) => part.isWordLike && /[\p{Script=Han}]/u.test(part.segment))
    .flatMap((part) => {
      const word = part.segment;
      if (PRESERVED_WORDS.has(word)) return word;
      const refined = [];
      let lexicalBuffer = "";
      const flushBuffer = () => {
        if (lexicalBuffer) refined.push(lexicalBuffer);
        lexicalBuffer = "";
      };
      Array.from(word).forEach((character) => {
        if (LEARNING_BOUNDARY_CHARS.has(character)) {
          flushBuffer();
          refined.push(character);
        } else {
          lexicalBuffer += character;
        }
      });
      flushBuffer();
      return refined;
    });
};

const analyzeSentenceLegacyV2 = async (sentence) => {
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

  const words = segmentChineseLegacyV2(sentence);
  if (words.length === 0) throw new Error("No Chinese words found");

  const getCharBreakdown = async (word) => {
    if (morphemeDict[word]) {
      return { topNote: morphemeDict[word], showTopArrow: true };
    }
    const chars = Array.from(word);
    if (chars.length < 2) return { topNote: "", showTopArrow: false };
    const meanings = [];
    for (const ch of chars) {
      if (ch === "子" || ch === "儿" || NO_DIRECT_MEANING_WORDS.has(ch)) {
        meanings.push("0");
      } else if (charDict[ch]) {
        meanings.push(charDict[ch]);
      } else {
        const res = await safeTranslate(ch, "th");
        meanings.push(res.translatedText && res.translatedText !== ch ? res.translatedText : "0");
      }
    }
    return { topNote: meanings.join(" + "), showTopArrow: true };
  };

  const [thaiSentence, englishSentence, wordDetails] = await Promise.all([
    safeTranslate(sentence, "th", true),
    safeTranslate(sentence, "en"),
    mapWithConcurrency(words, 4, async (word) => {
      const [result, breakdown] = await Promise.all([
        wordThaiDict[word] && pinyinDict[word]
          ? Promise.resolve({ translatedText: wordThaiDict[word], pinyin: pinyinDict[word] })
          : safeTranslate(word, "th", true),
        getCharBreakdown(word),
      ]);
      const hasDirectMeaning =
        !NO_DIRECT_MEANING_WORDS.has(word) &&
        result.translatedText &&
        result.translatedText !== word;
      return {
        hanzi: word,
        pinyin: result.pinyin || pinyinDict[word] || "",
        thai: hasDirectMeaning ? result.translatedText : (wordThaiDict[word] || "0"),
        ...breakdown,
      };
    }),
  ]);

  return {
    hanzi: sentence,
    pinyin: thaiSentence.pinyin || "",
    thai: thaiSentence.translatedText || "",
    english: englishSentence.translatedText || "",
    blocks: wordDetails,
  };
};

const analyzeWithGemini = async (sentences, apiKey, geminiModel = "gemini-2.0-flash") => {
  const safeModel = geminiModel === "gemini-2.5-flash" ? "gemini-2.5-flash" : "gemini-2.0-flash";
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${safeModel}:generateContent?key=${apiKey}`;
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
      return NextResponse.json({
        model: MODEL_METADATA,
        availableModels: AVAILABLE_MODELS,
      });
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
      availableModels: AVAILABLE_MODELS,
    });
  } catch (error) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}

// POST handler: analyze sentences using selected modelVersion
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

    const apiKey = body?.apiKey || request.headers.get("x-gemini-key") || process.env.GEMINI_API_KEY;
    const requestedVersion =
      body?.modelVersion ||
      (body?.mode === "ai" ? "gemini-2.0-flash" : "hsk-v3");

    // 1. Gemini AI models
    if (requestedVersion === "gemini-2.0-flash" || requestedVersion === "gemini-2.5-flash") {
      if (apiKey) {
        try {
          const aiResults = await analyzeWithGemini(sentences, apiKey, requestedVersion);
          return NextResponse.json({
            results: aiResults,
            source: requestedVersion,
            modelVersion: requestedVersion,
          });
        } catch (aiError) {
          console.warn(`AI (${requestedVersion}) failed, falling back to hsk-v3:`, aiError.message);
        }
      }
      // Graceful fallback to HSK Model v3.0 if no key or Gemini fails
      const fallbackResults = await mapWithConcurrency(sentences, 2, (sent) =>
        analyzeSentenceWithModelV3(sent)
      );
      return NextResponse.json({
        results: fallbackResults,
        source: "hsk-v3-fallback",
        modelVersion: "hsk-v3",
      });
    }

    // 2. Pure Offline HSK Model v3.0
    if (requestedVersion === "hsk-v3-offline") {
      const results = sentences.map((sent) => analyzeSentenceModelV3Offline(sent));
      return NextResponse.json({
        results,
        source: "hsk-v3-offline",
        modelVersion: "hsk-v3-offline",
      });
    }

    // 3. Legacy Smart Dictionary v2.0
    if (requestedVersion === "hsk-v2-legacy") {
      const results = await mapWithConcurrency(sentences, 2, (sent) =>
        analyzeSentenceLegacyV2(sent)
      );
      return NextResponse.json({
        results,
        source: "hsk-v2-legacy",
        modelVersion: "hsk-v2-legacy",
      });
    }

    // 4. Default: HSK Model v3.0 (Trained NLP + Hybrid)
    const results = await mapWithConcurrency(sentences, 2, (sent) =>
      analyzeSentenceWithModelV3(sent)
    );
    return NextResponse.json({
      results,
      source: "trained-model-v3",
      modelVersion: "hsk-v3",
    });
  } catch (error) {
    console.error("Sentence breakdown error:", error);
    return NextResponse.json(
      { error: "วิเคราะห์ประโยคไม่สำเร็จ กรุณาลองใหม่อีกครั้ง" },
      { status: 500 }
    );
  }
}
