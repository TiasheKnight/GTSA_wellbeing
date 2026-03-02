"""
Production-grade text processing pipeline with specialized models.

Architecture:
- Transcription: Whisper (local)
- Translation: Helsinki OPUS-MT (deterministic, lightweight)
- Emotion: xlm-roberta-sentiment (multilingual classifier)
- Moderation: toxic-bert + regex for PII
- Keywords: KeyBERT (embedding-based)
- Summarization & Titles: Flan-T5-base (instruction-tuned generative)

All models loaded once at startup (global singletons).
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from keybert import KeyBERT
import torch
import re
import os
from typing import Dict, Any


class FlanProcessor:
    def __init__(self, model_name: str = "google/mt5-large"):

        # Force CPU since you said no GPU
        self.device = torch.device("cpu")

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




# ============================================================================
# TRANSCRIPTION
# ============================================================================

def transcribe_audio(file_path: str) -> Dict[str, Any]:
    """
    Transcribe audio using Whisper.
    Supports English, Chinese, and 90+ other languages.
    """
    try:
        model = get_whisper_model()
        
        print(f"[WHISPER] Transcribing: {file_path}")
        result = model.transcribe(file_path, verbose=False)
        
        transcript = result.get("text", "").strip()
        detected_lang = result.get("language", "en")
        
        print(f"[WHISPER] Detected language: {detected_lang}")
        print(f"[WHISPER] Transcript length: {len(transcript)} chars")
        
        # Map Whisper language codes
        lang_map = {
            'zh': 'zh', 'yue': 'zh', 'zho': 'zh',
            'en': 'en', 'eng': 'en',
        }
        language = lang_map.get(detected_lang, detected_lang if detected_lang in ['zh', 'en'] else 'en')
        
        if not transcript:
            print("[WHISPER] WARNING: Transcription produced no text")
            transcript = "Audio content could not be transcribed clearly."
        
        return {'transcript': transcript, 'language': language}
    
    except ImportError:
        print("[WHISPER] ERROR: openai-whisper not installed")
        return {
            'transcript': "Audio transcription unavailable (Whisper not installed).",
            'language': 'en'
        }
    
    except Exception as e:
        print(f"[WHISPER] ERROR: {type(e).__name__}: {e}")
        return {'transcript': f"Audio transcription failed: {str(e)}", 'language': 'en'}



# ============================================================================
# TRANSLATION (Deterministic, no prompts)
# ============================================================================

def translate_to_english(text: str) -> str:
    """Translate from detected source language to English."""
    if not text or len(text.strip()) < 10:
        return text
    
    try:
        # Try Chinese→English first (most common)
        translator = get_translator_zh_en()
        result = translator(text, max_length=512)
        if result:
            return result[0]['translation_text'].strip()
        return text
    except Exception as e:
        print(f"[TRANSLATION] Error translating to English: {e}")
        return text


def translate_to_traditional_chinese(text: str) -> str:
    """Translate from English to Simplified Chinese."""
    if not text or len(text.strip()) < 10:
        return text
    
    try:
        translator = get_translator_en_zh()
        result = translator(text, max_length=512)
        if result:
            return result[0]['translation_text'].strip()
        return text
    except Exception as e:
        print(f"[TRANSLATION] Error translating to Chinese: {e}")
        return text



# ============================================================================
# EMOTION CLASSIFICATION (Dedicated classifier, not generative)
# ============================================================================

EMOTIONS = ['negative', 'neutral', 'positive']

def classify_emotion(text: str) -> str:
    """
    Classify emotion using xlm-roberta-sentiment.
    Returns one of: negative, neutral, positive.
    
    Map to user-friendly labels:
    - negative → sadness/anxiety/frustration
    - neutral → confusion
    - positive → healing
    """
    if not text or len(text.strip()) < 5:
        return 'neutral'
    
    try:
        classifier = get_emotion_classifier()
        result = classifier(text[:512])  # Truncate to 512 for efficiency
        
        if result and len(result) > 0:
            label = result[0][0]['label'].lower()
            score = result[0][0]['score']
            
            # Map roberta labels to our schema
            if label == 'positive':
                return 'healing'
            elif label == 'negative':
                # Could be sadness, anxiety, or frustration
                # For now, default to anxiety
                return 'anxiety'
            else:
                return 'confusion'  # neutral
        
        return 'neutral'
    
    except Exception as e:
        print(f"[EMOTION] Error classifying: {e}")
        return 'neutral'



# ============================================================================
# MODERATION (toxic-bert + regex for PII)
# ============================================================================

def detect_pii(text: str) -> bool:
    """
    Detect PII (Personally Identifiable Information) using regex + rule-based patterns.
    
    Patterns:
    - Email addresses
    - Phone numbers
    - ID numbers (SSN-like)
    - Names (heuristic: capitalized words patterns)
    """
    patterns = [
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
        r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # Phone (US format)
        r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
        r'\b\d{10,12}\b',  # ID numbers
    ]
    
    for pattern in patterns:
        if re.search(pattern, text):
            return True
    
    return False


def detect_toxicity(text: str) -> bool:
    """Detect abuse/toxic content using toxic-bert."""
    if not text or len(text.strip()) < 5:
        return False
    
    try:
        classifier = get_toxicity_classifier()
        result = classifier(text[:512])
        
        if result and len(result) > 0:
            label = result[0][0]['label'].lower()
            score = result[0][0]['score']
            
            # toxic-bert outputs "toxic" or "non-toxic"
            is_toxic = label == 'toxic' and score > 0.5
            return is_toxic
        
        return False
    
    except Exception as e:
        print(f"[TOXICITY] Error detecting: {e}")
        return False


def moderate_text(text: str) -> Dict[str, bool]:
    """Run full moderation suite."""
    pii = detect_pii(text)
    abuse = detect_toxicity(text)
    return {'pii': pii, 'abuse': abuse}


# ============================================================================
# KEYWORD EXTRACTION (KeyBERT, not generative)
# ============================================================================

def extract_keywords(text: str, lang: str, max_keywords: int = 3) -> str:
    """
    Extract keywords using KeyBERT (embedding-based, deterministic).
    Returns comma-separated string.
    """
    if not text or len(text.strip()) < 20:
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
    try:
        kw_model = get_keybert_model()
        keywords = kw_model.extract_keywords(
            text[:1000],  # Use first 1000 chars for efficiency
            language="chinese" if lang == 'zh' else "english",
            stop_words="english" if lang == 'en' else None,
            top_n=max_keywords
        )
        
        if keywords:
            kw_list = [kw for kw, score in keywords]
            return ','.join(kw_list)
        
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"
    
    except Exception as e:
        print(f"[KEYBERT] Error extracting keywords: {e}")
        return "故事,關鍵詞" if lang == 'zh' else "story,keywords"


# ============================================================================
# SUMMARIZATION & TITLE GENERATION (Flan-T5-base, deterministic)
# ============================================================================

def summarize(text: str, lang: str) -> str:
    """
    Summarize text using Flan-T5-base.
    Deterministic settings: do_sample=False, num_beams=4.
    """
    if not text or len(text.strip()) < 20:
        return "無法生成摘要" if lang == 'zh' else "Unable to generate summary"
    
    try:
        summarizer = get_summarizer()
        
        # Truncate to reasonable length
        text_input = text[:1000]
        
        if lang == 'zh':
            prompt = f"摘要以下文本，用繁體中文，2-3句話：\n\n{text_input}"
        else:
            prompt = f"Summarize the following text in 2-3 sentences:\n\n{text_input}"
        
        # Deterministic settings for production
        result = summarizer(
            prompt,
            max_length=150,
            do_sample=False,  # Deterministic
            num_beams=4       # Multi-beam search for quality
        )
        
        if result:
            summary = result[0]['generated_text'].strip()
            # Remove common prefixes
            for prefix in ["摘要:", "Summary:", "摘要：", "Summary :", "The summary is:", "故事摘要:", "摘要"]:
                if summary.startswith(prefix):
                    summary = summary[len(prefix):].strip()
            return summary if summary else ("無法生成摘要" if lang == 'zh' else "Unable to generate summary")
        
        return "無法生成摘要" if lang == 'zh' else "Unable to generate summary"
    
    except Exception as e:
        print(f"[SUMMARIZE] Error: {e}")
        return "無法生成摘要" if lang == 'zh' else "Unable to generate summary"


def generate_titles(text: str) -> Dict[str, str]:
    """
    Generate bilingual titles using Flan-T5-base.
    Deterministic: do_sample=False, num_beams=4.
    """
    if not text or len(text.strip()) < 20:
        return {'title_en': 'Untitled', 'title_zh': '無題'}
    
    try:
        summarizer = get_summarizer()
        text_input = text[:500]  # Shorter for title generation
        
        # English title
        prompt_en = f"Generate a short title (3-7 words) for this story:\n\n{text_input}"
        result_en = summarizer(
            prompt_en,
            max_length=32,
            do_sample=False,
            num_beams=4
        )
        title_en = result_en[0]['generated_text'].strip() if result_en else 'Untitled'
        
        # Chinese title
        prompt_zh = f"為這個故事產生一個簡短的標題（3-7個字）：\n\n{text_input}"
        result_zh = summarizer(
            prompt_zh,
            max_length=32,
            do_sample=False,
            num_beams=4
        )
        title_zh = result_zh[0]['generated_text'].strip() if result_zh else '無題'
        
        # Cleanup
        title_en = title_en or 'Untitled'
        title_zh = title_zh or '無題'
        
        # Remove common prefixes
        for prefix in ['Title:', '標題:', 'The title', '標題']:
            if title_en.startswith(prefix):
                title_en = title_en[len(prefix):].strip()
            if title_zh.startswith(prefix):
                title_zh = title_zh[len(prefix):].strip()
        
        return {'title_en': title_en, 'title_zh': title_zh}
    
    except Exception as e:
        print(f"[TITLES] Error: {e}")
        return {'title_en': 'Untitled', 'title_zh': '無題'}


# ============================================================================
# MAIN PROCESSING FUNCTIONS
# ============================================================================

def process(file_path: str, recording_language: str) -> Dict[str, Any]:
    """
    Process audio file: transcribe → translate → classify → extract → summarize.
    """
    # Transcribe
    t = transcribe_audio(file_path)
    transcript = t.get('transcript', '')
    lang = t.get('language', recording_language)
    
    print(f"[PROCESS] Transcript length: {len(transcript)} chars, language: {lang}")
    
    # Moderation
    moderation = moderate_text(transcript)
    
    # Translation
    if lang == 'zh':
        translation_zh = transcript
        translation_en = translate_to_english(transcript)
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)
    
    # Summary (2 languages)
    summary_en = summarize(transcript, 'en')
    summary_zh = summarize(transcript, 'zh')
    
    # Keywords (2 languages)
    keywords_en = extract_keywords(transcript, 'en')
    keywords_zh = extract_keywords(transcript, 'zh')
    
    # Emotion
    emotion = classify_emotion(transcript)
    
    # Titles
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
    """
    Process text directly (no transcription).
    Useful for testing or user-provided text input.
    """
    lang = recording_language or 'en'
    
    print(f"[PROCESS_TEXT] Input length: {len(transcript)} chars, language: {lang}")
    
    # Moderation
    moderation = moderate_text(transcript)
    
    # Translation
    if lang == 'zh':
        translation_zh = transcript
        translation_en = translate_to_english(transcript)
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)
    
    # Summary (2 languages)
    summary_en = summarize(transcript, 'en')
    summary_zh = summarize(transcript, 'zh')
    
    # Keywords (2 languages)
    keywords_en = extract_keywords(transcript, 'en')
    keywords_zh = extract_keywords(transcript, 'zh')
    
    # Emotion
    emotion = classify_emotion(transcript)
    
    # Titles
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
