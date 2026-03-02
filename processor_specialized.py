# processor_specialized.py

import re
import torch
from typing import Dict, Any
from transformers import pipeline
from keybert import KeyBERT

# ---------------------------------------------------------
# GLOBAL DEVICE CONFIG
# ---------------------------------------------------------

DEVICE = -1  # CPU (pipeline uses -1 for CPU)

# Use inference mode globally for speed
torch.set_grad_enabled(False)

# ---------------------------------------------------------
# LOAD MODELS ONCE (PER WORKER)
# ---------------------------------------------------------

print("[INIT] Loading summarization model...")

summarizer = pipeline(
    "text-generation",
    model="google/flan-t5-small",
    device=-1  # CPU
)

print("[INIT] Model loaded.")

print("[INIT] Loading translation models...")
translator_en_zh = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-en-zh",
    device=DEVICE
)

translator_zh_en = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-zh-en",
    device=DEVICE
)

print("[INIT] Loading emotion classifier...")
emotion_classifier = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
    device=DEVICE,
    top_k=1
)

print("[INIT] Loading toxicity classifier...")
toxicity_classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert",
    device=DEVICE,
    top_k=1
)

print("[INIT] Loading keyword extractor...")
keyword_model = KeyBERT()

print("[INIT] All models loaded successfully.")


# ---------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------

def detect_language_simple(text: str) -> str:
    """Simple heuristic for zh vs en."""
    if re.search(r'[\u4e00-\u9fff]', text):
        return "zh"
    return "en"


def contains_pii(text: str) -> bool:
    email = re.search(r"\S+@\S+\.\S+", text)
    phone = re.search(r"\b\d{8,}\b", text)
    return bool(email or phone)


# ---------------------------------------------------------
# CORE TASK FUNCTIONS
# ---------------------------------------------------------

def summarize(text: str, lang: str) -> str:
    if not text.strip():
        return "無法生成摘要" if lang == "zh" else "Unable to generate summary"

    if lang == "zh":
        prompt = f"請用2到3句話總結以下內容：\n{text}"
    else:
        prompt = f"Summarize this text in 2-3 sentences:\n{text}"

    with torch.inference_mode():
        output = summarizer(
            prompt,
            max_new_tokens=150,
            do_sample=False,
            num_beams=4
        )

    return output[0]["generated_text"].strip()


def translate(text: str, source_lang: str, target_lang: str) -> str:
    if source_lang == target_lang:
        return text

    with torch.inference_mode():
        if source_lang == "en" and target_lang == "zh":
            return translator_en_zh(text, max_length=512)[0]["translation_text"]
        elif source_lang == "zh" and target_lang == "en":
            return translator_zh_en(text, max_length=512)[0]["translation_text"]

    return text


def extract_keywords(text: str, lang: str) -> str:
    if not text.strip():
        return "故事,關鍵詞" if lang == "zh" else "story,keywords"

    keywords = keyword_model.extract_keywords(
        text,
        top_n=3,
        stop_words="english" if lang == "en" else None
    )

    return ",".join([kw[0] for kw in keywords])


def classify_emotion(text: str) -> str:
    if not text.strip():
        return "neutral"

    with torch.inference_mode():
        result = emotion_classifier(text[:512])[0]

    label = result["label"].lower()

    # Map sentiment to your categories
    if "negative" in label:
        return "sadness"
    if "positive" in label:
        return "healing"
    return "neutral"


def moderate_text(text: str) -> Dict[str, bool]:
    pii_flag = contains_pii(text)

    with torch.inference_mode():
        result = toxicity_classifier(text[:512])[0]

    abuse_flag = result["label"].lower() in ["toxic", "abusive"]

    return {
        "pii": pii_flag,
        "abuse": abuse_flag
    }


def generate_title(text: str, lang: str) -> str:
    if not text.strip():
        return "無題" if lang == "zh" else "Untitled"

    if lang == "zh":
        prompt = f"為以下故事生成一個簡短標題（3-7個字）：\n{text}"
    else:
        prompt = f"Create a short 3-7 word title for this story:\n{text}"

    with torch.inference_mode():
        output = summarizer(
            prompt,
            max_new_tokens=32,
            do_sample=False,
            num_beams=4
        )

    return output[0]["generated_text"].strip()


# ---------------------------------------------------------
# MAIN ENTRY
# ---------------------------------------------------------

def process_transcript(text: str) -> Dict[str, Any]:

    text = text.strip()
    if not text:
        return {"error": "Empty transcript"}

    language = detect_language_simple(text)

    moderation = moderate_text(text)

    translation_en = translate(text, language, "en")
    translation_zh = translate(text, language, "zh")

    summary_en = summarize(text, "en")
    summary_zh = summarize(text, "zh")

    keywords_en = extract_keywords(text, "en")
    keywords_zh = extract_keywords(text, "zh")

    emotion = classify_emotion(text)

    title_en = generate_title(text, "en")
    title_zh = generate_title(text, "zh")

    return {
        "transcript": text,
        "language": language,
        "translation_en": translation_en,
        "translation_zh": translation_zh,
        "summary_en": summary_en,
        "summary_zh": summary_zh,
        "keywords_en": keywords_en,
        "keywords_zh": keywords_zh,
        "emotion": emotion,
        "moderation": moderation,
        "title_en": title_en,
        "title_zh": title_zh
    }
import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import Dict, Any

# -------------------------
# Summarization Model
# -------------------------
print("[INIT] Loading summarization model...")
summ_tokenizer = AutoTokenizer.from_pretrained("google/mt5-small")
summ_model = AutoModelForSeq2SeqLM.from_pretrained("google/mt5-small")
summ_model.to(torch.device("cpu"))
summ_model.eval()
print("[INIT] Summarization model loaded.")

# -------------------------
# Translation Models
# -------------------------
print("[INIT] Loading translation models...")
# English -> Chinese
trans_en_zh_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
trans_en_zh_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-zh")

# Chinese -> English
trans_zh_en_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
trans_zh_en_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
print("[INIT] Translation models loaded.")

# -------------------------
# Core generation helper
# -------------------------
def generate_text(prompt: str, max_tokens: int = 150, do_sample: bool = True):
    """Helper function for all text generation tasks using Flan-T5."""
    inputs = summ_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = summ_model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=do_sample,
        temperature=0.7,
        top_p=0.9,
        num_beams=1
    )
    return summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# -------------------------
# Summarization
# -------------------------
def summarize_text(text: str, lang: str):
    if lang == 'zh':
        prompt = f"請用2到3句話總結以下文字：\n{text}"
    else:
        prompt = f"Summarize the following text in 2-3 sentences:\n{text}"
    return generate_text(prompt, max_tokens=150)

# -------------------------
# Translation
# -------------------------
def translate_en_to_zh(text: str):
    inputs = trans_en_zh_tokenizer(text, return_tensors="pt", truncation=True)
    outputs = trans_en_zh_model.generate(**inputs)
    return trans_en_zh_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def translate_zh_to_en(text: str):
    inputs = trans_zh_en_tokenizer(text, return_tensors="pt", truncation=True)
    outputs = trans_zh_en_model.generate(**inputs)
    return trans_zh_en_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def translate_to_traditional_chinese(text: str):
    return translate_en_to_zh(text)

def translate_to_english(text: str):
    return translate_zh_to_en(text)

# -------------------------
# Audio transcription
# -------------------------
def transcribe_audio(file_path: str) -> Dict[str, Any]:
    try:
        import whisper
        from opencc import OpenCC  # pip install opencc-python-reimplemented

        model = whisper.load_model("base")  # CPU-friendly
        result = model.transcribe(file_path, verbose=False)
        transcript = result.get("text", "").strip()
        detected_lang = result.get("language", "en")

        # Convert Simplified Chinese to Traditional
        if detected_lang in ['zh', 'yue', 'zho'] and transcript:
            cc = OpenCC('s2t')  # Simplified -> Traditional
            transcript = cc.convert(transcript)

        # Map language code
        lang_map = {'zh': 'zh', 'yue': 'zh', 'zho': 'zh', 'en': 'en', 'eng': 'en'}
        language = lang_map.get(detected_lang, 'en')

        if not transcript:
            transcript = "Audio content could not be transcribed clearly."

        return {'transcript': transcript, 'language': language}

    except ImportError as e:
        print("[WHISPER] whisper or opencc not installed.")
        print(e)
        return {'transcript': "Audio transcription unavailable (Whisper or OpenCC not installed).", 'language': 'en'}

    except Exception as e:
        print(f"[WHISPER] ERROR: {e}")
        return {'transcript': f"Audio transcription failed: {str(e)}", 'language': 'en'}
    
# -------------------------
# Keyword extraction
# -------------------------
def extract_keywords(text: str, lang: str) -> str:
    if not text.strip():
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    if lang == 'zh':
        prompt = f"請從以下文字提取3個關鍵詞，用逗號分隔，不要多餘文字：\n{text}"
    else:
        prompt = f"Extract exactly 3 keywords from the following text, separated by commas, no extra text:\n{text}"
    keywords = generate_text(prompt, max_tokens=64)
    keywords_list = [k.strip() for k in keywords.split(",") if k.strip()]
    if not keywords_list:
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    return ','.join(keywords_list[:3])

# -------------------------
# Emotion classification
# -------------------------
EMOTIONS = ['sadness', 'anger', 'anxiety', 'confusion', 'frustration', 'healing']
def classify_emotion(text: str) -> str:
    prompt = f"Classify the overall emotion of this text into exactly one of these labels: {', '.join(EMOTIONS)}. Reply ONLY with the label.\n{text}"
    out = generate_text(prompt, max_tokens=32).lower()
    for e in EMOTIONS:
        if e in out:
            return e
    return 'healing'

# -------------------------
# Title generation
# -------------------------
def generate_titles(text: str) -> Dict[str, str]:
    title_en = generate_text(f"Create a short English title (3-7 words) for:\n{text}", max_tokens=32) or "Untitled"
    title_zh = generate_text(f"為這個故事創建一個簡短的中文標題（3-7個字）：\n{text}", max_tokens=32) or "無題"
    return {'title_en': title_en, 'title_zh': title_zh}

# -------------------------
# Moderation
# -------------------------
def moderate_text(text: str) -> Dict[str, bool]:
    prompt = f"Does this text contain personal identifiable information (PII)? Reply yes/no.\nThen, does it contain abuse or self-harm content? Reply yes/no.\n{text}"
    out = generate_text(prompt, max_tokens=64).lower()
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    pii = 'yes' in lines[0] if len(lines) > 0 else False
    abuse = 'yes' in lines[1] if len(lines) > 1 else False
    return {'pii': pii, 'abuse': abuse}

# -------------------------
# Full pipeline
# -------------------------
def process_text(transcript: str, recording_language: str='en') -> Dict[str, Any]:
    lang = recording_language or 'en'
    moderation = moderate_text(transcript)
    if lang == 'zh':
        translation_zh = transcript
        translation_en = translate_to_english(transcript)
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)
    summary_zh = summarize_text(transcript, 'zh')
    summary_en = summarize_text(transcript, 'en')
    keywords_zh = extract_keywords(transcript, 'zh')
    keywords_en = extract_keywords(transcript, 'en')
    emotion = classify_emotion(transcript)
    titles = generate_titles(transcript)
    return {
        'transcript': transcript,
        'language': lang,
        'translation_zh': translation_zh,
        'translation_en': translation_en,
        'summary_zh': summary_zh,
        'summary_en': summary_en,
        'keywords_zh': keywords_zh,
        'keywords_en': keywords_en,
        'emotion': emotion,
        'moderation': moderation,
        'title_zh': titles['title_zh'],
        'title_en': titles['title_en']
    }

def process(file_path: str, recording_language: str='en') -> Dict[str, Any]:
    t = transcribe_audio(file_path)
    transcript = t.get('transcript','')
    lang = t.get('language', recording_language)
    return process_text(transcript, lang)

# ----- Legacy wrapper -----
def process_transcript(text: str) -> Dict[str, Any]:
    return process_text(text, 'en')


#_________________________________________________________
#_________________________________________________________

# import torch
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from typing import Dict, Any

# # -------------------------
# # Summarization / Instruction Model
# # -------------------------
# print("[INIT] Loading Flan-T5 model...")
# summ_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
# summ_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
# summ_model.to(torch.device("cpu"))
# summ_model.eval()
# print("[INIT] Flan-T5 model loaded.")

# # -------------------------
# # Translation Models
# # -------------------------
# print("[INIT] Loading translation models...")
# trans_en_zh_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
# trans_en_zh_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
# trans_zh_en_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
# trans_zh_en_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
# print("[INIT] Translation models loaded.")

# # -------------------------
# # Generation helper
# # -------------------------
# def generate_text(prompt: str, max_tokens: int = 150):
#     inputs = summ_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
#     outputs = summ_model.generate(
#         **inputs,
#         max_new_tokens=max_tokens,
#         do_sample=False,
#         num_beams=4
#     )
#     return summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# # -------------------------
# # Summarization
# # -------------------------
# def summarize_text(text: str, lang: str):
#     if lang == 'zh':
#         prompt = f"請用繁體中文2到3句話總結以下文字：\n{text}\n請只輸出總結文字。"
#     else:
#         prompt = f"Summarize the following text in 2-3 clear sentences:\n{text}\nOnly return the summary."
#     return generate_text(prompt, max_tokens=150)

# # -------------------------
# # Translation
# # -------------------------
# def translate_en_to_zh(text: str):
#     inputs = trans_en_zh_tokenizer(text, return_tensors="pt", truncation=True)
#     outputs = trans_en_zh_model.generate(**inputs)
#     return trans_en_zh_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# def translate_zh_to_en(text: str):
#     inputs = trans_zh_en_tokenizer(text, return_tensors="pt", truncation=True)
#     outputs = trans_zh_en_model.generate(**inputs)
#     return trans_zh_en_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# def translate_to_traditional_chinese(text: str):
#     zh_simp = translate_en_to_zh(text)
#     try:
#         from opencc import OpenCC
#         cc = OpenCC('s2t')
#         return cc.convert(zh_simp)
#     except ImportError:
#         return zh_simp

# def translate_to_english(text: str):
#     return translate_zh_to_en(text)

# # -------------------------
# # Audio transcription
# # -------------------------
# def transcribe_audio(file_path: str) -> Dict[str, Any]:
#     try:
#         import whisper
#         from opencc import OpenCC

#         model = whisper.load_model("base")
#         result = model.transcribe(file_path, verbose=False)
#         transcript = result.get("text", "").strip()
#         detected_lang = result.get("language", "en")

#         if detected_lang in ['zh', 'yue', 'zho'] and transcript:
#             cc = OpenCC('s2t')
#             transcript = cc.convert(transcript)

#         lang_map = {'zh': 'zh', 'yue': 'zh', 'zho': 'zh', 'en': 'en', 'eng': 'en'}
#         language = lang_map.get(detected_lang, 'en')
#         if not transcript:
#             transcript = "Audio content could not be transcribed clearly."
#         return {'transcript': transcript, 'language': language}

#     except Exception as e:
#         print(f"[WHISPER] ERROR: {e}")
#         return {'transcript': "Audio transcription failed.", 'language': 'en'}

# # -------------------------
# # Keywords
# # -------------------------
# def extract_keywords(text: str, lang: str) -> str:
#     if not text.strip():
#         return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
#     if lang == 'zh':
#         prompt = f"請從以下文字提取3個關鍵詞，用逗號分隔，不要其他文字：\n{text}"
#     else:
#         prompt = f"Extract exactly 3 keywords from the following text, separated by commas, no extra text:\n{text}"
#     keywords = generate_text(prompt, max_tokens=64)
#     keywords_list = [k.strip() for k in keywords.split(",") if k.strip()]
#     if not keywords_list:
#         return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
#     return ','.join(keywords_list[:3])

# # -------------------------
# # Emotion
# # -------------------------
# EMOTIONS = ['sadness', 'anger', 'anxiety', 'confusion', 'frustration', 'healing']
# def classify_emotion(text: str) -> str:
#     prompt = f"Classify the overall emotion of this text into exactly one of these labels: {', '.join(EMOTIONS)}. Reply only with the label.\n{text}"
#     out = generate_text(prompt, max_tokens=32).lower()
#     for e in EMOTIONS:
#         if e in out:
#             return e
#     return 'healing'

# # -------------------------
# # Title generation
# # -------------------------
# def generate_titles(text: str) -> Dict[str, str]:
#     title_en = generate_text(f"Provide a short English title (3-7 words) for the following text. Only return the title:\n{text}", max_tokens=32) or "Untitled"
#     title_zh = generate_text(f"提供一個繁體中文短標題（3-7個字）如下文字。只輸出標題：\n{text}", max_tokens=32) or "無題"
#     return {'title_en': title_en, 'title_zh': title_zh}

# # -------------------------
# # Moderation
# # -------------------------
# def moderate_text(text: str) -> Dict[str, bool]:
#     prompt = f"Does this text contain personal identifiable information (PII)? Reply yes/no.\nThen, does it contain abuse or self-harm content? Reply yes/no.\n{text}"
#     out = generate_text(prompt, max_tokens=64).lower()
#     lines = [l.strip() for l in out.splitlines() if l.strip()]
#     pii = 'yes' in lines[0] if len(lines) > 0 else False
#     abuse = 'yes' in lines[1] if len(lines) > 1 else False
#     return {'pii': pii, 'abuse': abuse}

# # -------------------------
# # Full pipeline
# # -------------------------
# def process_text(transcript: str, recording_language: str='en') -> Dict[str, Any]:
#     lang = recording_language or 'en'
#     moderation = moderate_text(transcript)
#     if lang == 'zh':
#         translation_zh = transcript
#         translation_en = translate_to_english(transcript)
#     else:
#         translation_en = transcript
#         translation_zh = translate_to_traditional_chinese(transcript)
#     summary_zh = summarize_text(transcript, 'zh')
#     summary_en = summarize_text(transcript, 'en')
#     keywords_zh = extract_keywords(transcript, 'zh')
#     keywords_en = extract_keywords(transcript, 'en')
#     emotion = classify_emotion(transcript)
#     titles = generate_titles(transcript)
#     return {
#         'transcript': transcript,
#         'language': lang,
#         'translation_zh': translation_zh,
#         'translation_en': translation_en,
#         'summary_zh': summary_zh,
#         'summary_en': summary_en,
#         'keywords_zh': keywords_zh,
#         'keywords_en': keywords_en,
#         'emotion': emotion,
#         'moderation': moderation,
#         'title_zh': titles['title_zh'],
#         'title_en': titles['title_en']
#     }

# def process(file_path: str, recording_language: str='en') -> Dict[str, Any]:
#     t = transcribe_audio(file_path)
#     transcript = t.get('transcript','')
#     lang = t.get('language', recording_language)
#     return process_text(transcript, lang)

# def process_transcript(text: str) -> Dict[str, Any]:
#     return process_text(text, 'en')

#_________________________________________________________
#_________________________________________________________

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from typing import Dict, Any

# # -------------------------
# # Summarization Model
# # -------------------------
# print("[INIT] Loading summarization model...")
# summ_tokenizer = AutoTokenizer.from_pretrained("google/mt5-base")
# summ_model = AutoModelForSeq2SeqLM.from_pretrained("google/mt5-base")
# summ_model.to(torch.device("cpu"))
# summ_model.eval()
# print("[INIT] Summarization model loaded.")

# # -------------------------
# # Translation Models
# # -------------------------
# print("[INIT] Loading translation models...")
# trans_en_zh_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh")
# trans_en_zh_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-zh")

# trans_zh_en_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
# trans_zh_en_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-zh-en")
# print("[INIT] Translation models loaded.")

# # -------------------------
# # Core generation helper
# # -------------------------
# def generate_text(prompt: str, max_tokens: int = 150, do_sample: bool = True) -> str:
#     inputs = summ_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
#     outputs = summ_model.generate(
#         **inputs,
#         max_new_tokens=max_tokens,
#         do_sample=do_sample,
#         temperature=0.7,
#         top_p=0.9,
#         num_beams=3
#     )
#     return summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# # -------------------------
# # Summarization
# # -------------------------
# def summarize_text(text: str, lang: str = 'en') -> str:
#     if not text.strip():
#         return "無法生成摘要" if lang=='zh' else "Unable to generate summary"
    
#     # Provide explicit instructions including output language
#     if lang == 'zh':
#         prompt = f"請用繁體中文用2到3句話總結以下文字：\n{text}"
#     else:
#         prompt = f"Summarize the following text in English in 2-3 sentences:\n{text}"
    
#     inputs = summ_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
#     outputs = summ_model.generate(
#         **inputs,
#         max_new_tokens=200,
#         do_sample=False,  # deterministic output
#         num_beams=4
#     )
#     return summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# # -------------------------
# # Translation
# # -------------------------
# def translate_en_to_zh(text: str) -> str:
#     inputs = trans_en_zh_tokenizer(text, return_tensors="pt", truncation=True)
#     outputs = trans_en_zh_model.generate(**inputs)
#     return trans_en_zh_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# def translate_zh_to_en(text: str) -> str:
#     inputs = trans_zh_en_tokenizer(text, return_tensors="pt", truncation=True)
#     outputs = trans_zh_en_model.generate(**inputs)
#     return trans_zh_en_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

# def translate_to_traditional_chinese(text: str) -> str:
#     return translate_en_to_zh(text)

# def translate_to_english(text: str) -> str:
#     return translate_zh_to_en(text)

# # -------------------------
# # Audio transcription
# # -------------------------
# def transcribe_audio(file_path: str) -> Dict[str, Any]:
#     try:
#         import whisper
#         from opencc import OpenCC  # pip install opencc-python-reimplemented

#         model = whisper.load_model("base")  # CPU-friendly
#         result = model.transcribe(file_path, verbose=False)
#         transcript = result.get("text", "").strip()
#         detected_lang = result.get("language", "en")

#         if detected_lang in ['zh', 'yue', 'zho'] and transcript:
#             cc = OpenCC('s2t')  # Simplified -> Traditional
#             transcript = cc.convert(transcript)

#         lang_map = {'zh': 'zh', 'yue': 'zh', 'zho': 'zh', 'en': 'en', 'eng': 'en'}
#         language = lang_map.get(detected_lang, 'en')

#         if not transcript:
#             transcript = "Audio content could not be transcribed clearly."

#         return {'transcript': transcript, 'language': language}

#     except ImportError as e:
#         print("[WHISPER] whisper or opencc not installed.")
#         return {'transcript': "Audio transcription unavailable.", 'language': 'en'}

#     except Exception as e:
#         print(f"[WHISPER] ERROR: {e}")
#         return {'transcript': f"Audio transcription failed: {str(e)}", 'language': 'en'}

# # -------------------------
# # Keyword extraction
# # -------------------------
# def extract_keywords(text: str, lang: str) -> str:
#     if not text.strip():
#         return "故事,關鍵詞" if lang=='zh' else "story,keywords"
    
#     if lang == 'zh':
#         prompt = f"請從以下文字提取3個關鍵詞，用繁體中文，並用逗號分隔，不要多餘文字：\n{text}"
#     else:
#         prompt = f"Extract 3 keywords from the following text in English, separated by commas:\n{text}"
    
#     inputs = summ_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
#     outputs = summ_model.generate(
#         **inputs,
#         max_new_tokens=32,
#         do_sample=False,
#         num_beams=4
#     )
#     keywords = summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
#     # Clean and ensure 3 keywords max
#     keywords_list = [k.strip() for k in keywords.replace("，",",").split(",") if k.strip()]
#     return ','.join(keywords_list[:3]) if keywords_list else ("故事,關鍵詞" if lang=='zh' else "story,keywords")

# # -------------------------
# # Emotion classification
# # -------------------------
# EMOTIONS = ['sadness', 'anger', 'anxiety', 'confusion', 'frustration', 'healing']
# def classify_emotion(text: str) -> str:
#     prompt = f"classify emotion: {text}"
#     out = generate_text(prompt, max_tokens=32).lower()
#     for e in EMOTIONS:
#         if e in out:
#             return e
#     return 'healing'

# # -------------------------
# # Title generation
# # -------------------------
# def generate_titles(text: str) -> Dict[str, str]:
#     # English title
#     prompt_en = f"Create a short English title (3-7 words) for the following text:\n{text}"
#     inputs = summ_tokenizer(prompt_en, return_tensors="pt", truncation=True, max_length=512)
#     outputs = summ_model.generate(**inputs, max_new_tokens=16, do_sample=False, num_beams=4)
#     title_en = summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip() or "Untitled"

#     # Chinese title
#     prompt_zh = f"為以下文字創建一個短中文標題（3-7個字）：\n{text}"
#     inputs = summ_tokenizer(prompt_zh, return_tensors="pt", truncation=True, max_length=512)
#     outputs = summ_model.generate(**inputs, max_new_tokens=16, do_sample=False, num_beams=4)
#     title_zh = summ_tokenizer.decode(outputs[0], skip_special_tokens=True).strip() or "無題"

#     return {"title_en": title_en, "title_zh": title_zh}

# # -------------------------
# # Moderation
# # -------------------------
# def moderate_text(text: str) -> Dict[str, bool]:
#     prompt = f"moderate: {text}"
#     out = generate_text(prompt, max_tokens=32).lower()
#     pii = 'pii' in out
#     abuse = 'abuse' in out
#     return {'pii': pii, 'abuse': abuse}

# # -------------------------
# # Full pipeline
# # -------------------------
# def process_text(transcript: str, recording_language: str='en') -> Dict[str, Any]:
#     lang = recording_language or 'en'
#     moderation = moderate_text(transcript)
#     translation_zh = transcript if lang=='zh' else translate_to_traditional_chinese(transcript)
#     translation_en = transcript if lang=='en' else translate_to_english(transcript)
#     summary_zh = summarize_text(transcript, 'zh')
#     summary_en = summarize_text(transcript, 'en')
#     keywords_zh = extract_keywords(transcript, 'zh')
#     keywords_en = extract_keywords(transcript, 'en')
#     emotion = classify_emotion(transcript)
#     titles = generate_titles(transcript)
#     return {
#         'transcript': transcript,
#         'language': lang,
#         'translation_zh': translation_zh,
#         'translation_en': translation_en,
#         'summary_zh': summary_zh,
#         'summary_en': summary_en,
#         'keywords_zh': keywords_zh,
#         'keywords_en': keywords_en,
#         'emotion': emotion,
#         'moderation': moderation,
#         'title_zh': titles['title_zh'],
#         'title_en': titles['title_en']
#     }

# def process(file_path: str, recording_language: str='en') -> Dict[str, Any]:
#     t = transcribe_audio(file_path)
#     transcript = t.get('transcript','')
#     lang = t.get('language', recording_language)
#     return process_text(transcript, lang)

# def process_transcript(text: str) -> Dict[str, Any]:
#     return process_text(text, 'en')