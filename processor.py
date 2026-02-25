from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import json
import os
from typing import Dict, Any

# Use Flan-T5 Small - stable and efficient
# Handles both English and Chinese reasonably well with good prompts
# MODEL_NAME = "google/flan-t5-small"
MODEL_NAME = "google/mt5-small"


class FlanProcessor:
    def __init__(self, model_name: str = MODEL_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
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
        prompt = (
            "You are a kind mental health assistant.\n\n"
            "User text:\n"
            f"{transcript}\n\n"
            "Please do ALL of the following:\n"
            "1) Briefly summarize how the user is feeling in English.\n"
            "2) Briefly summarize how the user is feeling in Traditional Chinese.\n"
            "3) Give a short, gentle coping suggestion in English.\n\n"
            "Format your answer as plain text with clear line breaks, not JSON."
        )
        return prompt


    # def _build_prompt(self, transcript: str) -> str:
    #     # Keep JSON structure simple for testing
    #     prompt = f"""You are an NLP assistant. Please summarize the text below in English and Chinese. Text:{transcript}. Return your answer in plain text format."""
    #     return prompt

    def process_transcript(self, transcript: str):
        # Limit length to keep prompt manageable
        transcript = transcript[:2000]

        prompt = self._build_prompt(transcript)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_length=256,
            min_length=16,
            # use a few beams for more robust decoding
            num_beams=4,
            early_stopping=True,
            temperature=0.7,
            do_sample=True,
        )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        # Always return a dict with raw_output so the API never returns an empty string
        if not result:
            print("MODEL RAW OUTPUT WAS EMPTY; returning fallback message.")
            result = "The model did not generate a response. Please try again with a shorter or clearer input."

        return {"raw_output": result}

    def generate(self, prompt: str, max_length: int = 256) -> str:
        """Generate free-text from an arbitrary prompt."""
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            min_length=8,
            num_beams=4,
            early_stopping=True,
            temperature=0.7,
            do_sample=False,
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


def summarize(text: str, lang: str) -> str:
    if not text or len(text.strip()) == 0:
        return "無法生成摘要" if lang == 'zh' else "Unable to generate summary"
    
    if lang == 'zh':
        # Improved Chinese prompt for mT5
        prompt = f"摘要這個故事，用繁體中文，2到3句話：\n\n{text}"
    else:
        # Simplified English prompt
        prompt = f"Summarize this story in 2-3 sentences:\n\n{text}"
    
    result = flan_query(prompt, max_length=150)
    # Clean up result
    result = result.strip()
    # Remove common prefixes that might be added
    for prefix in ["摘要:", "Summary:", "摘要：", "Summary :", "The summary is:", "故事摘要:", "摘要", "Summary"]:
        if result.startswith(prefix):
            result = result[len(prefix):].strip()
    
    return result if result.strip() else ("無法生成摘要" if lang == 'zh' else "Unable to generate summary")


def extract_keywords(text: str, lang: str) -> str:
    if not text or len(text.strip()) == 0:
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
    lang_label = '繁體中文' if lang == 'zh' else 'English'
    prompt = f"From the following text, extract exactly 3 keywords in {lang_label}. Return ONLY the 3 keywords separated by commas, nothing else.\n\nText:\n{text}"
    result = flan_query(prompt, max_length=64)
    
    # Clean up result
    result = result.strip()
    if not result or result.lower() in ['keywords:', '']:
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
    # Ensure we have keywords
    keywords = [k.strip() for k in result.split(',') if k.strip()]
    if not keywords:
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
    return ','.join(keywords[:3])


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


def generate_titles(text: str) -> Dict[str, str]:
    if not text or len(text.strip()) == 0:
        return {'title_en': 'Untitled', 'title_zh': '無題'}
    
    # Generate English title
    prompt_en = f"Create a short title (3-7 words) for this story:\n\n{text}"
    title_en = flan_query(prompt_en, max_length=32).strip()
    
    # Generate Chinese title separately for better results
    prompt_zh = f"為這個故事創建一個簡短的標題（3-7個字）：\n\n{text}"
    title_zh = flan_query(prompt_zh, max_length=32).strip()
    
    # Clean up titles
    title_en = title_en or 'Untitled'
    title_zh = title_zh or '無題'
    
    return {'title_en': title_en, 'title_zh': title_zh}


def moderate_text(text: str) -> Dict[str, bool]:
    prompt = f"Does the following text contain personal identifiable information (PII)? Reply yes or no. Then on a new line, does it contain abuse or self-harm content? Reply yes or no.\n\n{text}"
    out = flan_query(prompt, max_length=64).lower()
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    pii = 'yes' in lines[0] if len(lines) >= 1 else False
    abuse = 'yes' in lines[1] if len(lines) >= 2 else False
    return {'pii': bool(pii), 'abuse': bool(abuse)}


def translate_to_traditional_chinese(text: str) -> str:
    prompt = f"Translate the following text to Traditional Chinese, preserving meaning:\n\n{text}"
    return flan_query(prompt)


def translate_to_english(text: str) -> str:
    prompt = f"Translate the following text to English, preserving meaning:\n\n{text}"
    return flan_query(prompt)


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


def process_text(transcript: str, recording_language: str) -> Dict[str, Any]:
    lang = recording_language or 'en'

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


def process_transcript(text: str) -> Dict[str, Any]:
    """Legacy function for backward compatibility with worker_api.py"""
    return process_text(text, 'en')
