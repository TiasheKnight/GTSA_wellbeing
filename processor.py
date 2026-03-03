import json
import os
from typing import Dict, Any

# NOTE: Large LLM usage removed. This module now performs only
# transcription (Whisper if installed) and lightweight translation via
# `deep_translator`. Summaries, keyword extraction and other AI tasks
# have been disabled per project decision.


# Singleton instance to avoid reloading repeatedly
_processor = None

def get_processor() -> None:
    # No longer using a processor
    return None


def flan_query(prompt: str, max_length: int = 256) -> str:
    # Return a simple placeholder when a model would otherwise be used.
    return ""


# Lightweight replacements for ai_worker functions, using Flan-T5 locally
def transcribe_audio(file_path: str) -> Dict[str, Any]:
    """Transcribe audio using OpenAI's Whisper model (open-source).
    Returns transcript and detected language.
    Supports: English, Chinese (Simplified & Traditional), and 90+ other languages.
    """
    try:
        import whisper
        
        # Load the base model (smaller, faster)
        # For better Chinese support, consider upgrading to "small" or "medium"
        model = whisper.load_model("base")
        
        print(f"[WHISPER] Transcribing: {file_path}")
        
        # Transcribe with language detection
        result = model.transcribe(file_path, verbose=False)
        transcript = result.get("text", "").strip()
        detected_lang = result.get("language", "en")
        
        print(f"[WHISPER] Detected language: {detected_lang}")
        print(f"[WHISPER] Transcript length: {len(transcript)} chars")
        
        # Map Whisper language codes to our codes
        lang_map = {
            'zh': 'zh',
            'yue': 'zh',  # Cantonese
            'zho': 'zh',
            'en': 'en',
            'eng': 'en',
        }
        language = lang_map.get(detected_lang, detected_lang if detected_lang in ['zh', 'en'] else 'en')
        
        if not transcript:
            print("[WHISPER] WARNING: Transcription produced no text")
            transcript = "Audio content could not be transcribed clearly."
        
        return {'transcript': transcript, 'language': language}
    
    except ImportError:
        print("[WHISPER] ERROR: whisper not installed")
        print("[WHISPER] Install with: pip install openai-whisper")
        print("[WHISPER] For better Chinese support, also run: pip install -U openai-whisper")
        base = os.path.basename(file_path)
        return {'transcript': f"", 'language': 'en'}
    
    except Exception as e:
        print(f"[WHISPER] ERROR during transcription: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        # Return a meaningful fallback
        base = os.path.basename(file_path)
        return {'transcript': f"Audio transcription failed: {str(e)}", 'language': 'en'}


# def summarize(text: str, lang: str) -> str:
#     if not text or len(text.strip()) == 0:
#         return "無法生成摘要" if lang == 'zh' else "Unable to generate summary"
    
#     if lang == 'zh':
#         # Improved Chinese prompt for mT5
#         # prompt = f"摘要這個故事，用繁體中文，2到3句話：\n\n{text}"
#         prompt = f"Summarize this story in 2-3 sentences:\n\n{text}"
#     else:
#         # Simplified English prompt
#         prompt = f"Summarize this story in 2-3 sentences:\n\n{text}"
    
#     result = flan_query(prompt, max_length=150)
#     # Clean up result
#     result = result.strip()
#     # Remove common prefixes that might be added
#     for prefix in ["摘要:", "Summary:", "摘要：", "Summary :", "The summary is:", "故事摘要:", "摘要", "Summary"]:
#         if result.startswith(prefix):
#             result = result[len(prefix):].strip()
    
#     return result if result.strip() else ("無法生成摘要" if lang == 'zh' else "Unable to generate summary")



def summarize(text: str, lang: str) -> str:
    # Summaries are disabled per project decision.
    return ""

# def extract_keywords(text: str, lang: str) -> str:
#     if not text or len(text.strip()) == 0:
#         return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
#     lang_label = '繁體中文' if lang == 'zh' else 'English'
#     prompt = f"From the following text, extract exactly 3 keywords. Return ONLY the 3 keywords separated by commas, nothing else.\n\nText:\n{text}"
#     result = flan_query(prompt, max_length=64)
    
#     # Clean up result
#     result = result.strip()
#     if not result or result.lower() in ['keywords:', '']:
#         return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
#     # Ensure we have keywords
#     keywords = [k.strip() for k in result.split(',') if k.strip()]
#     if not keywords:
#         return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
#     return ','.join(keywords[:3])



def extract_keywords(text: str, lang: str) -> str:
    # Keyword extraction disabled — return empty placeholder
    return ""


EMOTIONS = ['sadness', 'anger', 'anxiety', 'confusion', 'frustration', 'healing']


def classify_emotion(text: str) -> str:
    # Simple heuristic: default to 'healing' if unknown
    return 'healing'


# def generate_titles(text: str) -> Dict[str, str]:
#     if not text or len(text.strip()) == 0:
#         return {'title_en': 'Untitled', 'title_zh': '無題'}
    
#     # Generate English title
#     prompt_en = f"Create a short title (3-7 words) for this story:\n\n{text}"
#     title_en = flan_query(prompt_en, max_length=32).strip()
    
#     # Generate Chinese title separately for better results
#     prompt_zh = f"為這個故事創建一個簡短的標題（3-7個字）：\n\n{text}"
#     title_zh = flan_query(prompt_zh, max_length=32).strip()
    
#     # Clean up titles
#     title_en = title_en or 'Untitled'
#     title_zh = title_zh or '無題'
    
#     return {'title_en': title_en, 'title_zh': title_zh}

def generate_titles(text: str) -> Dict[str, str]:
    # Do not generate titles via AI; return placeholders and rely on manual input/translation
    return {'title_en': None, 'title_zh': None}

def moderate_text(text: str) -> Dict[str, bool]:
    # Minimal moderation: assume safe by default; admins can review reported stories
    return {'pii': False, 'abuse': False}

# from transformers import MarianMTModel, MarianTokenizer

# # English -> Traditional Chinese
# model_name_en2zh = "Helsinki-NLP/opus-mt-en-zh"
# tokenizer_en2zh = MarianTokenizer.from_pretrained(model_name_en2zh)
# model_en2zh = MarianMTModel.from_pretrained(model_name_en2zh)

# def translate_to_traditional_chinese(text: str) -> str:
#     inputs = tokenizer_en2zh([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model_en2zh.generate(**inputs, max_new_tokens=128)
#     return tokenizer_en2zh.decode(outputs[0], skip_special_tokens=True)


# # Traditional Chinese -> English
# model_name_zh2en = "Helsinki-NLP/opus-mt-zh-en"
# tokenizer_zh2en = MarianTokenizer.from_pretrained(model_name_zh2en)
# model_zh2en = MarianMTModel.from_pretrained(model_name_zh2en)

# def translate_to_english(text: str) -> str:
#     inputs = tokenizer_zh2en([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model_zh2en.generate(**inputs, max_new_tokens=128)
#     return tokenizer_zh2en.decode(outputs[0], skip_special_tokens=True)

#___________________________
#___________________________

from deep_translator import GoogleTranslator

def translate_to_traditional_chinese(text: str) -> str:
    return GoogleTranslator(source='en', target='zh-TW').translate(text)

def translate_to_english(text: str) -> str:
    return GoogleTranslator(source='zh-TW', target='en').translate(text)

#___________________________
#___________________________

# def translate_keywords_to_traditional_chinese(keywords_en: str) -> str:
#     words = [k.strip() for k in keywords_en.split(',') if k.strip()]
#     translated = [GoogleTranslator(source='en', target='zh-TW').translate(w) for w in words]
#     return ','.join(translated)

# def translate_to_traditional_chinese(text: str) -> str:
#     prompt = f"Translate the following text to Traditional Chinese, preserving meaning:\n\n{text}"
#     return flan_query(prompt)


# def translate_to_english(text: str) -> str:
#     prompt = f"Translate the following text to English, preserving meaning:\n\n{text}"
#     return flan_query(prompt)

#___________________________
#___________________________

# from transformers import MarianMTModel, MarianTokenizer

# # English -> Traditional Chinese
# model_name = "Helsinki-NLP/opus-mt-en-zh"
# tokenizer = MarianTokenizer.from_pretrained(model_name)
# model = MarianMTModel.from_pretrained(model_name)

# def translate_to_traditional_chinese(text: str) -> str:
#     inputs = tokenizer([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model.generate(**inputs, max_new_tokens=128)
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# # Chinese -> English
# model_name_en = "Helsinki-NLP/opus-mt-zh-en"
# tokenizer_en = MarianTokenizer.from_pretrained(model_name_en)
# model_en = MarianMTModel.from_pretrained(model_name_en)

# def translate_to_english(text: str) -> str:
#     inputs = tokenizer_en([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model_en.generate(**inputs, max_new_tokens=128)
#     return tokenizer_en.decode(outputs[0], skip_special_tokens=True)

def process(file_path: str, recording_language: str) -> Dict[str, Any]:
    # Lightweight processing: transcribe (if available) and provide translations only.
    t = transcribe_audio(file_path)
    transcript = t.get('transcript', '')
    lang = t.get('language', recording_language)

    if lang == 'zh':
        translation_zh = transcript
        # attempt to translate to English; if translator fails, leave blank
        try:
            translation_en = translate_to_english(transcript) if transcript else ''
        except Exception:
            translation_en = ''
    else:
        translation_en = transcript
        try:
            translation_zh = translate_to_traditional_chinese(transcript) if transcript else ''
        except Exception:
            translation_zh = ''

    return {
        'transcript': transcript,
        'language': lang,
        'translation_zh': translation_zh,
        'translation_en': translation_en
    }


# def process_text(transcript: str, recording_language: str) -> Dict[str, Any]:
#     lang = recording_language or 'en'

#     moderation = moderate_text(transcript)

#     if lang == 'zh':
#         translation_zh = transcript
#         translation_en = translate_to_english(transcript)
#     else:
#         translation_en = transcript
#         translation_zh = translate_to_traditional_chinese(transcript)

#     summary_zh = summarize(transcript, 'zh')
#     summary_en = summarize(transcript, 'en')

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
#         'title_zh': titles.get('title_zh'),
#         'title_en': titles.get('title_en')
#     }

# def process_text(transcript: str, recording_language: str) -> Dict[str, Any]:
#     lang = recording_language or 'en'

#     # Always translate Chinese to English first
#     if lang == 'zh':
#         translation_en = translate_to_english(transcript)
#         translation_zh = transcript
#     else:
#         translation_en = transcript
#         translation_zh = translate_to_traditional_chinese(transcript)

#     # Perform all NLP tasks in English
#     moderation = moderate_text(translation_en)
#     summary_en = summarize(translation_en, 'en')
#     keywords_en = extract_keywords(translation_en, 'en')
#     emotion = classify_emotion(translation_en)
#     titles = generate_titles(translation_en)

#     # Translate English outputs to Traditional Chinese
#     summary_zh = translate_to_traditional_chinese(summary_en)
#     keywords_zh = translate_to_traditional_chinese(keywords_en)
#     title_zh = translate_to_traditional_chinese(titles.get('title_en'))

#     return {
#         'transcript': transcript,
#         'language': lang,
#         'translation_en': translation_en,
#         'translation_zh': translation_zh,
#         'summary_en': summary_en,
#         'summary_zh': summary_zh,
#         'keywords_en': keywords_en,
#         'keywords_zh': keywords_zh,
#         'emotion': emotion,
#         'moderation': moderation,
#         'title_en': titles.get('title_en'),
#         'title_zh': title_zh
#     }
def process_text(transcript: str, recording_language: str) -> Dict[str, Any]:
    lang = recording_language or 'en'

    if lang == 'zh':
        translation_zh = transcript
        try:
            translation_en = translate_to_english(transcript) if transcript else ''
        except Exception:
            translation_en = ''
    else:
        translation_en = transcript
        try:
            translation_zh = translate_to_traditional_chinese(transcript) if transcript else ''
        except Exception:
            translation_zh = ''

    return {
        'transcript': transcript,
        'language': lang,
        'translation_zh': translation_zh,
        'translation_en': translation_en
    }

def process_transcript(text: str) -> Dict[str, Any]:
    """Legacy function for backward compatibility with worker_api.py"""
    return process_text(text, 'en')
