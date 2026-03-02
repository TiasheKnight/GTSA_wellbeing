from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import json
import os
from typing import Dict, Any

# Use Flan-T5 Small - stable and efficient
# Handles both English and Chinese reasonably well with good prompts
# MODEL_NAME = "google/flan-t5-small"
MODEL_NAME = "google/flan-t5-large"  # slightly larger for better quality, still manageable on CPU


class FlanProcessor:
    def __init__(self, model_name: str = "google/flan-t5-large"):
        # Force CPU since you said no GPU
        # self.device = torch.device("cpu")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        print("Loading model (this may take a while)...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            dtype=torch.float32,  # safest for CPU
            low_cpu_mem_usage=True      # reduces RAM spike during load
        )

        self.model.to(self.device)
        self.model.eval()  # disable dropout for inference
        # You can tweak generation defaults here if needed, e.g.:
        # self.model.config.num_beams = 4

    # def _build_prompt(self, transcript: str) -> str:
    #     """
    #     Build a plain-text instruction prompt for Flan-T5.

    #     This must return a STRING, not a dict or pipeline output,
    #     otherwise tokenization / generation can break and produce
    #     empty outputs.
    #     """
    #     # Simple bilingual summary prompt
    #     prompt = (
    #         "You are an NLP assistant. Please summarize the text below in both "
    #         "English and Chinese.\n\n"
    #         f"Text: {transcript}\n\n"
    #         "Return your answer in plain text format with an English summary "
    #         "followed by a Chinese summary."
    #     )
    #     classifier = self.model.generate(prompt)
    #     result = self.tokenizer.decode(classifier[0], skip_special_tokens=True)
    #     return result


    def _build_prompt(self, transcript: str) -> str:
        """
        Build a plain-text instruction prompt for Flan-T5.

        Keep it simple and let the model answer in free text;
        we’ll just return the raw string to the caller.
        """
        # Keep prompt short and explicit for better stability on mT5
        prompt = f"Summarize the following text clearly:\n\n{transcript}"
        return prompt


    # def _build_prompt(self, transcript: str) -> str:
    #     # Keep JSON structure simple for testing
    #     prompt = f"""You are an NLP assistant. Please summarize the text below in English and Chinese. Text:{transcript}. Return your answer in plain text format."""
    #     return prompt

    def process_transcript(self, transcript: str):
        # CPU-friendly truncation
        transcript = transcript[:1000]

        prompt = self._build_prompt(transcript)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)

        # Use no grad and CPU-optimized sampling (no beams >1)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_beams=1,
            )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        # Always return a dict with raw_output so the API never returns an empty string
        if not result:
            print("MODEL RAW OUTPUT WAS EMPTY; returning fallback message.")
            result = "The model did not generate a response. Please try again with a shorter or clearer input."

        return {"raw_output": result}

    def generate(self, prompt: str, max_length: int = 256) -> str:
        """Generate free-text from an arbitrary prompt."""
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_beams=1,
            )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return result


# Singleton instance to avoid reloading repeatedly
_processor = None

def get_processor():
    global _processor
    if _processor is None:
        _processor = FlanProcessor()
    return _processor


def flan_query(prompt: str, max_length: int = 256) -> str:
    proc = get_processor()
    return proc.generate(prompt, max_length=max_length)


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
        return {'transcript': f"Audio transcription unavailable (Whisper not installed).", 'language': 'en'}
    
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
    if not text.strip():
        return "無法生成摘要" if lang == 'zh' else "Unable to generate summary"

    # Always generate in English
    prompt = f"Summarize this story in 2-3 sentences:\n\n{text}"
    summary_en = flan_query(prompt, max_length=150).strip()

    # If Traditional Chinese requested, translate
    if lang == 'zh':
        return translate_to_traditional_chinese(summary_en)
    return summary_en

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
    if not text.strip():
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"

    # Always generate English keywords
    prompt = f"From the following text, extract exactly 3 keywords. Return ONLY the 3 keywords separated by commas, nothing else.\n\n{text}"
    keywords_en = flan_query(prompt, max_length=64).strip()
    keywords_en = ','.join([k.strip() for k in keywords_en.split(',')[:3]])

    if lang == 'zh':
        # Translate each keyword to Traditional Chinese
        words = [translate_to_traditional_chinese(w) for w in keywords_en.split(',')]
        return ','.join(words)
    return keywords_en


EMOTIONS = ['sadness', 'anger', 'anxiety', 'confusion', 'frustration', 'healing']


def classify_emotion(text: str) -> str:
    """Classify emotion more robustly by looking for complete word matches."""
    prompt = f"Classify the overall emotion of this text into exactly one of these labels: {', '.join(EMOTIONS)}. Reply with ONLY the single label, nothing else.\n\nText:\n{text}"
    out = flan_query(prompt, max_length=32).lower().strip()
    
    # Extract first word from output (in case model adds extra text)
    first_word = out.split()[0] if out.split() else ''
    
    # Check for exact matches first
    for e in EMOTIONS:
        if first_word == e or out == e:
            return e
    
    # If no exact match, check for substring matches more carefully
    # Prioritize less common words to avoid false positives
    for e in ['sadness', 'anxiety', 'confusion', 'frustration', 'healing', 'anger']:
        if e in out:
            return e
    
    # Default to healing if nothing matches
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
    prompt = f"Create a short title (3-7 words) for this story:\n\n{text}"
    title_en = flan_query(prompt, max_length=32).strip()
    title_en = title_en or "Untitled"
    title_zh = translate_to_traditional_chinese(title_en)
    return {'title_en': title_en, 'title_zh': title_zh}

def moderate_text(text: str) -> Dict[str, bool]:
    prompt = f"Does the following text contain personal identifiable information (PII)? Reply yes or no. Then on a new line, does it contain abuse or self-harm content? Reply yes or no.\n\n{text}"
    out = flan_query(prompt, max_length=64).lower()
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    pii = 'yes' in lines[0] if len(lines) >= 1 else False
    abuse = 'yes' in lines[1] if len(lines) >= 2 else False
    return {'pii': bool(pii), 'abuse': bool(abuse)}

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
    t = transcribe_audio(file_path)
    transcript = t.get('transcript', '')
    lang = t.get('language', recording_language)

    moderation = moderate_text(transcript)

    if lang == 'zh':
        translation_zh = transcript
        translation_en = translate_to_english(transcript)
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)

    summary_zh = summarize(transcript, 'zh')
    summary_en = summarize(transcript, 'en')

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
        'title_zh': titles.get('title_zh'),
        'title_en': titles.get('title_en')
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

    # Always translate Chinese to English first for NLP processing
    if lang == 'zh':
        translation_en = translate_to_english(transcript)
        translation_zh = transcript
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)

    # Perform all NLP tasks in English
    moderation = moderate_text(translation_en)
    summary_en = summarize(translation_en, 'en')
    keywords_en = extract_keywords(translation_en, 'en')
    emotion = classify_emotion(translation_en)
    titles = generate_titles(translation_en)

    # Translate English outputs to Traditional Chinese
    summary_zh = translate_to_traditional_chinese(summary_en)
    keywords_zh = translate_to_traditional_chinese(keywords_en)
    title_zh = translate_to_traditional_chinese(titles.get('title_en'))

    return {
        'transcript': transcript,
        'language': lang,
        'translation_en': translation_en,
        'translation_zh': translation_zh,
        'summary_en': summary_en,
        'summary_zh': summary_zh,
        'keywords_en': keywords_en,
        'keywords_zh': keywords_zh,
        'emotion': emotion,
        'moderation': moderation,
        'title_en': titles.get('title_en'),
        'title_zh': title_zh
    }

def process_transcript(text: str) -> Dict[str, Any]:
    """Legacy function for backward compatibility with worker_api.py"""
    return process_text(text, 'en')
