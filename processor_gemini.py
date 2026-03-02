import os
import json
from typing import Dict, Any

# Google GenAI client for Gemini text generation
try:
    from google import genai
except ImportError:
    genai = None

# openai is still imported for Whisper audio transcription if desired
import openai

# optionally configure OpenAI for Whisper transcription
OPENAI_KEY = os.environ.get("OPENAI_API_KEY")
if OPENAI_KEY:
    openai.api_key = OPENAI_KEY

# default Gemini model for Google; can override with GEMINI_MODEL env var
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")

# instantiate Google GenAI client if available
CLIENT = genai.Client() if genai else None


def gemini_query(prompt: str, max_tokens: int = 256) -> str:
    """Send a prompt to Google's Gemini model via the GenAI client.

    Falls back to empty string if the client isn't configured.  We keep
    OPENAI_KEY around only for audio transcription; text generation uses
    Google GenAI.  """
    if CLIENT is None:
        # no google genai installed/initialized
        return ""
    try:
        # The google-genai SDK's generate_content accepts `model` and `contents`.
        # Some versions don't accept a max_output_tokens kwarg, so avoid passing it.
        resp = CLIENT.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        # `resp.text` contains the generated plain-text output in the GenAI SDK
        return getattr(resp, "text", "").strip()
    except Exception as e:
        print(f"[GEMINI QUERY ERROR] {e}")
        return ""

# transcription helper (uses remote Whisper via OpenAI if API key present)
def transcribe_audio(file_path: str) -> Dict[str, Any]:
    # """Transcribe audio using OpenAI's Whisper API (requires OPENAI_API_KEY).

    # Returns a dict with `transcript` and `language` fields, identical to
    # processor.transcribe_audio signature. If the API key is missing or
    # transcription fails, returns a placeholder message.
    # """
    # if not OPENAI_KEY:
    #     return {"transcript": "Audio transcription unavailable", "language": "en"}

    # try:
    #     with open(file_path, "rb") as f:
    #         resp = openai.Audio.transcribe("whisper-1", f)
    #     transcript = resp.get("text", "").strip()
    #     # optionally perform language detection via the model
    #     lang = "en"
    #     try:
    #         detect = gemini_query(
    #             "Detect whether the following text is English or Chinese. "
    #             "Reply with 'en' or 'zh'.\n\nText: " + transcript,
    #             max_tokens=8,
    #         )
    #         if "zh" in detect.lower():
    #             lang = "zh"
    #     except Exception:
    #         pass
    #     return {"transcript": transcript or "", "language": lang}
    # except Exception as e:
    #     print(f"[WHISPER API ERROR] {e}")
    #     return {"transcript": "Audio transcription failed", "language": "en"}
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



# text-processing helpers

def summarize(text: str, lang: str) -> str:
    if not text.strip():
        return "無法生成摘要" if lang == "zh" else "Unable to generate summary"

    if lang == "zh":
        prompt = f"請用繁體中文將以下故事摘要成 2 至 3 句話：\n\n{text}"
    else:
        prompt = f"Summarize the following story in 2–3 sentences:\n\n{text}"

    result = gemini_query(prompt, max_tokens=150)
    result = result.strip()
    for prefix in ["摘要:", "Summary:", "摘要：", "Summary :", "The summary is:", "故事摘要:", "摘要", "Summary"]:
        if result.startswith(prefix):
            result = result[len(prefix) :].strip()
    return result or ("無法生成摘要" if lang == "zh" else "Unable to generate summary")


def extract_keywords(text: str, lang: str) -> str:
    if not text.strip():
        return "故事,關鍵詞" if lang == "zh" else "story,keywords"

    lang_label = "繁體中文" if lang == "zh" else "English"
    prompt = (
        f"From the following text, extract exactly 3 keywords in {lang_label}. "
        "Return ONLY the 3 keywords separated by commas, nothing else.\n\nText:\n" + text
    )
    result = gemini_query(prompt, max_tokens=64).strip()
    if not result or result.lower() in ["keywords:", ""]:
        return "故事,關鍵詞" if lang == "zh" else "story,keywords"
    keywords = [k.strip() for k in result.split(",") if k.strip()]
    return ",".join(keywords[:3]) if keywords else ("故事,關鍵詞" if lang == "zh" else "story,keywords")


EMOTIONS = ["sadness", "anger", "anxiety", "confusion", "frustration", "healing"]

def classify_emotion(text: str) -> str:
    prompt = (
        "Classify the overall emotion of this text into exactly one of these labels: "
        + ", ".join(EMOTIONS)
        + ". Reply with ONLY the single label, nothing else.\n\nText:\n"
        + text
    )
    out = gemini_query(prompt, max_tokens=32).lower().strip()
    first_word = out.split()[0] if out.split() else ""
    for e in EMOTIONS:
        if first_word == e or out == e:
            return e
    for e in ["sadness", "anxiety", "confusion", "frustration", "healing", "anger"]:
        if e in out:
            return e
    return "healing"


def generate_titles(text: str) -> Dict[str, str]:
    if not text.strip():
        return {"title_en": "Untitled", "title_zh": "無題"}

    prompt_en = (
        "Create a short title (3-7 words) for this story:\n\n" + text
    )
    title_en = gemini_query(prompt_en, max_tokens=32).strip()
    prompt_zh = (
        "為這個故事創建一個簡短的標題（3-7個字）：\n\n" + text
    )
    title_zh = gemini_query(prompt_zh, max_tokens=32).strip()
    return {"title_en": title_en or "Untitled", "title_zh": title_zh or "無題"}


def moderate_text(text: str) -> Dict[str, bool]:
    prompt = (
        "Does the following text contain personal identifiable information (PII)? "
        "Reply yes or no. Then on a new line, does it contain abuse or self-harm content? "
        "Reply yes or no.\n\n" + text
    )
    out = gemini_query(prompt, max_tokens=64).lower()
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    pii = "yes" in lines[0] if len(lines) >= 1 else False
    abuse = "yes" in lines[1] if len(lines) >= 2 else False
    return {"pii": bool(pii), "abuse": bool(abuse)}


def translate_to_traditional_chinese(text: str) -> str:
    prompt = f"Translate the following text to Traditional Chinese, preserving meaning:\n\n{text}"
    return gemini_query(prompt)


def translate_to_english(text: str) -> str:
    prompt = f"Translate the following text to English, preserving meaning:\n\n{text}"
    return gemini_query(prompt)


def process(file_path: str, recording_language: str) -> Dict[str, Any]:
    t = transcribe_audio(file_path)
    transcript = t.get("transcript", "")
    lang = t.get("language", recording_language)

    moderation = moderate_text(transcript)

    if lang == "zh":
        translation_zh = transcript
        translation_en = translate_to_english(transcript)
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)

    summary_zh = summarize(transcript, "zh")
    summary_en = summarize(transcript, "en")

    keywords_zh = extract_keywords(transcript, "zh")
    keywords_en = extract_keywords(transcript, "en")

    emotion = classify_emotion(transcript)

    titles = generate_titles(transcript)

    return {
        "transcript": transcript,
        "language": lang,
        "translation_zh": translation_zh,
        "translation_en": translation_en,
        "summary_zh": summary_zh,
        "summary_en": summary_en,
        "keywords_zh": keywords_zh,
        "keywords_en": keywords_en,
        "emotion": emotion,
        "moderation": moderation,
        "title_zh": titles.get("title_zh"),
        "title_en": titles.get("title_en"),
    }


def process_text(transcript: str, recording_language: str) -> Dict[str, Any]:
    lang = recording_language or "en"

    moderation = moderate_text(transcript)

    if lang == "zh":
        translation_zh = transcript
        translation_en = translate_to_english(transcript)
    else:
        translation_en = transcript
        translation_zh = translate_to_traditional_chinese(transcript)

    summary_zh = summarize(transcript, "zh")
    summary_en = summarize(transcript, "en")

    keywords_zh = extract_keywords(transcript, "zh")
    keywords_en = extract_keywords(transcript, "en")

    emotion = classify_emotion(transcript)

    titles = generate_titles(transcript)

    return {
        "transcript": transcript,
        "language": lang,
        "translation_zh": translation_zh,
        "translation_en": translation_en,
        "summary_zh": summary_zh,
        "summary_en": summary_en,
        "keywords_zh": keywords_zh,
        "keywords_en": keywords_en,
        "emotion": emotion,
        "moderation": moderation,
        "title_zh": titles.get("title_zh"),
        "title_en": titles.get("title_en"),
    }


def process_transcript(text: str) -> Dict[str, Any]:
    """Legacy function for backward compatibility with worker_api.py"""
    return process_text(text, "en")
