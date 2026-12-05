# HSK 300 v3 — Chinese Sentence Breakdown Model (`hsk300-v3-chinese-breakdown-model`)

โมเดล NLP สำหรับตัดคำ แยกโครงสร้างประโยค ถอดพินอิน แปลความหมายรายคำ และถอดรากศัพท์ภาษาจีน-ไทย ที่เทรนจากข้อมูลทั้งหมดในโฟลเดอร์ **`HSK 300 ประโยค 3`** (Week 1–15 ล่าสุด + ประโยคเพิ่มเติมจาก `ที่แปะ 300 ประโยค2.docx`)

---

## 1. สถาปัตยกรรมโมเดล (Model Architecture)

โมเดลประกอบด้วย 4 องค์ประกอบหลัก ทำงานร่วมกันแบบ Offline 100% (`< 1 ms / ประโยค`) ไม่ต้องพึ่งไลบรารีหนัก:

1. **Averaged Structured Perceptron + Exact Viterbi Decoder (BIES Word Segmentation)**
   - แปลงประโยคจีนเป็นแท็ก `B` (Begin), `I` (Inside), `E` (End), `S` (Single)
   - ใช้ฟีเจอร์ 10,494 น้ำหนัก (Character unigrams/bigrams, Class trigrams, Reduplication, Content-run length, Dictionary-dropout boundary features `p=0.70`)
   - ถอดรหัสลำดับคำที่ดีที่สุดด้วย Viterbi Algorithm พร้อม Transition Constraints
2. **Context-Aware Thai Gloss Disambiguator**
   - ทำนายความหมายภาษาไทยตามบริบทคำหน้า–คำหลัง `P(thai | word, prev_word, next_word)`
3. **Context-Aware Pinyin Predictor + Character Backoff**
   - ทำนายพินอินตามบริบท (จัดการคำหลายเสียง เช่น `了`, `一`, `不`, `好`, `都`) และประกอบพินอินระดับอักษรสำหรับคำใหม่
4. **Positional Morpheme Composer (`topNote` & `showTopArrow`)**
   - เรียนรู้การจับคู่รากศัพท์ตามตำแหน่งอักษร (`prefix`, `middle`, `suffix`) เช่น `子/儿` ท้ายคำ → `0`, `电` → `ไฟฟ้า`, `冰` → `น้ำแข็ง`, `箱` → `กล่อง`
   - สามารถสร้างคำอธิบายรากศัพท์ (`A + B`) สำหรับคำประสมใหม่ที่ไม่เคยอยู่ในชุดเทรนได้อัตโนมัติ

---

## 2. ผลการประเมิน (5-Fold Cross-Validation บนประโยคที่ไม่เคยเห็น)

| Metric | 5-Fold CV Score |
|---|---|
| **Word Segmentation F1** | **88.03%** (Precision 88.25% / Recall 87.81%) |
| **Exact Sentence Segmentation** | **73.20%** (99.35% on Training Set) |
| **Pinyin Accuracy (Covered)** | **98.22%** |
| **Top-Arrow Classifier Accuracy** | **98.43%** |
| **Thai Gloss Accuracy (Covered)** | **82.34%** |

---

## 3. ไฟล์ทั้งหมดในชุดโมเดล

- `chinese_parser_model.json` (555.7 KB) — ไฟล์น้ำหนักโมเดลที่เทรนเสร็จสมบูรณ์ (ใช้ได้ทั้ง Python และ JavaScript/Node.js)
- `predict.py` — โปรแกรมรันโมเดลแบบ Standalone (Python Standard Library 100%)
- `train_model.py` — สคริปต์เทรนโมเดลใหม่ทั้งหมดจากไฟล์ `.docx`
- `dataset_all.jsonl` / `train.jsonl` / `val.jsonl` — ชุดข้อมูล 306 ประโยคในฟอร์แมต Chat JSONL สำหรับนำไป Fine-tune LLM (OpenAI / Gemini / Qwen / Llama)
- `evaluation_report.json` — รายงานผล Cross-Validation และสถิติโมเดล

---

## 4. วิธีใช้งานโมเดล (Usage)

### ใช้งานผ่าน Command Line (Python)
```bash
python3 predict.py "明天我想去北京看电影。"
python3 predict.py --json "爸爸喜欢喝热茶。"
```

### ใช้งานในโค้ด Python
```python
from predict import ChineseBreakdownModel

model = ChineseBreakdownModel("chinese_parser_model.json")
result = model.predict("明天我想去北京看电影。")
print(result["blocks"])
```

### ใช้งานผ่าน Web API (`chinese-app`)
- **POST** `/api/sentence-breakdown` (เลือก `mode: "model"` หรือ default `"smart"` ซึ่งใช้โมเดลที่เทรนนี้เป็นตัวหลัก)
- **GET** `/api/sentence-breakdown?info=model` (ดูข้อมูลและค่าความแม่นยำของโมเดล)
