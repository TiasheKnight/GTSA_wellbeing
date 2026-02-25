import os
import json
import openai
import time
from typing import Dict, Any

OPENAI_KEY = os.environ.get('OPENAI_API_KEY')
if OPENAI_KEY:
    openai.api_key = OPENAI_KEY

EMOTIONS = ['sadness', 'anger', 'anxiety', 'confusion', 'frustration', 'healing']

def _mock_outputs(recording_language: str) -> Dict[str, Any]:
    # Minimal deterministic mock outputs if no API key provided
    sample_transcript = {
        'zh': '這是一段測試轉錄內容，代表使用者的聲音敘述。',
        'en': 'This is a test transcription representing the user story.'
    }

    transcript = sample_transcript.get(recording_language, sample_transcript['en'])
    return {
        'transcript': transcript,
        'language': recording_language,
        'translation_zh': transcript if recording_language == 'zh' else '翻譯示例',
        'translation_en': transcript if recording_language == 'en' else 'Example translation',
        'summary_zh': '測試摘要（中文）',
        'summary_en': 'Test summary (English).',
        'keywords_zh': '測試,範例,故事',
        'keywords_en': 'test,example,story',
        'emotion': 'healing',
        'moderation': {'pii': False, 'abuse': False}
    }

def transcribe_audio(file_path: str) -> Dict[str, Any]:
    """Transcribe audio using OpenAI Whisper (if available) or mock."""
    if not OPENAI_KEY:
        return _mock_outputs('en')

    try:
        with open(file_path, 'rb') as f:
            resp = openai.Audio.transcribe('whisper-1', f)
        # `resp` may be a dict-like with 'text'
        transcript = resp.get('text') if isinstance(resp, dict) else str(resp)
        # Basic language detection: ask model
        # For simplicity, use a short prompt
        detect_resp = openai.ChatCompletion.create(
            model='gpt-4o-mini',
            messages=[{'role':'system','content':'You are a language detection assistant.'},
                      {'role':'user','content':f"Detect language for this text: {transcript}. Reply only the ISO code (en or zh)."}]
        )
        lang_guess = detect_resp['choices'][0]['message']['content'].strip().lower()
        language = 'zh' if 'zh' in lang_guess else 'en'

        return {'transcript': transcript, 'language': language}
    except Exception:
        return _mock_outputs('en')

def call_llm_for(text: str, system: str, user: str, model: str = 'gpt-4o-mini') -> str:
    if not OPENAI_KEY:
        return ''
    resp = openai.ChatCompletion.create(model=model, messages=[{'role':'system','content':system}, {'role':'user','content':user}], temperature=0.2)
    return resp['choices'][0]['message']['content'].strip()

def summarize(text: str, lang: str) -> str:
    if not OPENAI_KEY:
        return 'Test summary.'
    if lang == 'zh':
        prompt = f"請用中文撰寫一個 100 到 150 字的摘要：\n\n{text}"
    else:
        prompt = f"Please write a 50-80 word summary in English:\n\n{text}"
    return call_llm_for(text, 'You produce concise summaries.', prompt)

def extract_keywords(text: str, lang: str) -> str:
    if not OPENAI_KEY:
        return 'test,example,story'
    prompt = 'Extract the top 3 keywords from the following text, return as comma-separated words only.\n\n' + text
    return call_llm_for(text, 'You extract concise keywords.', prompt)

def classify_emotion(text: str) -> str:
    if not OPENAI_KEY:
        return 'healing'
    prompt = 'Classify the overall emotion of this text into one of: sadness, anger, anxiety, confusion, frustration, healing. Reply with only the single label.' + '\n\n' + text
    out = call_llm_for(text, 'You are an emotion classifier.', prompt).lower()
    for e in EMOTIONS:
        if e in out:
            return e
    return 'healing'

def generate_title(text: str, lang: str) -> str:
    if not OPENAI_KEY:
        # Fallback: first 5-7 words
        words = text.split()
        return ' '.join(words[:7]) if len(words) > 0 else 'Untitled'
    prompt = f"Create a concise, evocative title for the following {('Chinese' if lang=='zh' else 'English')} story (5-7 words max):\n\n{text}"
    return call_llm_for(text, 'You generate short evocative titles.', prompt)
    
def generate_titles(text: str, lang: str) -> Dict[str, str]:
    """
    Return a pair of titles: Traditional Chinese (`title_zh`) and English (`title_en`).
    If an API key is not available, derive simple fallbacks from the text.
    """
    if not OPENAI_KEY:
        words = text.split()
        base = ' '.join(words[:7]) if len(words) > 0 else 'Untitled'
        # naive fallback: use same base for both languages
        return {'title_en': base, 'title_zh': base}

    # Ask the model to produce both titles in one response to reduce calls
    prompt = (
        "Create two concise, evocative titles for the following story.\n"
        "Return the results as plain text with the English title on the first line and the Traditional Chinese title on the second line.\n"
        "Each title should be 3-7 words.\n\n"
        f"Story:\n{text}"
    )
    out = call_llm_for(text, 'You generate short evocative titles (English + Traditional Chinese).', prompt)
    # Expect two lines; fallback gracefully
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    title_en = ''
    title_zh = ''
    if len(lines) >= 2:
        title_en = lines[0]
        title_zh = lines[1]
    elif len(lines) == 1:
        # Try to detect language of single-line output
        single = lines[0]
        # crude detection: contains CJK?
        if any('\u4e00' <= ch <= '\u9fff' for ch in single):
            title_zh = single
            title_en = single
        else:
            title_en = single
            title_zh = single
    else:
        title_en = generate_title(text, 'en')
        title_zh = generate_title(text, 'zh')

    return {'title_en': title_en, 'title_zh': title_zh}

def moderate_text(text: str) -> Dict[str, bool]:
    if not OPENAI_KEY:
        return {'pii': False, 'abuse': False}
    try:
        mod = openai.Moderation.create(input=text)
        results = mod['results'][0]
        abuse = results.get('categories', {}).get('self-harm', False) or results.get('categories', {}).get('harassment', False)
        # Simple PII heuristic: ask the model
        pii_check = call_llm_for(text, 'You detect if text contains personal identifiable info (pii).', 'Does this text contain PII (yes/no)?')
        pii = 'yes' in pii_check.lower()
        return {'pii': pii, 'abuse': bool(abuse)}
    except Exception:
        return {'pii': False, 'abuse': False}

def process(file_path: str, recording_language: str) -> Dict[str, Any]:
    # 1. Transcribe
    t = transcribe_audio(file_path)
    transcript = t.get('transcript', '')
    lang = t.get('language', recording_language)

    # 2. Moderation
    moderation = moderate_text(transcript)

    # 3. Translation
    if OPENAI_KEY:
        if lang == 'zh':
            translation_en = call_llm_for(transcript, 'Translate to English.', f"Translate to English:\n\n{transcript}")
            translation_zh = transcript
        else:
            translation_zh = call_llm_for(transcript, 'Translate to Chinese.', f"Translate to Traditional Chinese:\n\n{transcript}")
            translation_en = transcript
    else:
        translation_zh = transcript if lang == 'zh' else '翻譯示例'
        translation_en = transcript if lang == 'en' else 'Example translation'

    # 4. Summary
    summary_zh = summarize(transcript, 'zh') if OPENAI_KEY else '測試摘要（中文）'
    summary_en = summarize(transcript, 'en') if OPENAI_KEY else 'Test summary (English).'

    # 5. Keywords
    keywords_zh = extract_keywords(transcript, 'zh')
    keywords_en = extract_keywords(transcript, 'en')

    # 6. Emotion
    emotion = classify_emotion(transcript)
    
    # 7. Titles (both languages)
    titles = generate_titles(transcript, lang)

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
    Process a *text-only* story (no audio file), producing the same structured
    output as `process`, but skipping transcription.
    """
    # 1. Language: trust the provided recording_language as primary signal
    lang = recording_language or 'en'

    # 2. Moderation
    moderation = moderate_text(transcript)

    # 3. Translation
    if OPENAI_KEY:
        if lang == 'zh':
            translation_en = call_llm_for(
                transcript,
                'Translate to English.',
                f"Translate to English:\n\n{transcript}"
            )
            translation_zh = transcript
        else:
            translation_zh = call_llm_for(
                transcript,
                'Translate to Chinese.',
                f"Translate to Traditional Chinese:\n\n{transcript}"
            )
            translation_en = transcript
    else:
        translation_zh = transcript if lang == 'zh' else '翻譯示例'
        translation_en = transcript if lang == 'en' else 'Example translation'

    # 4. Summary
    summary_zh = summarize(transcript, 'zh') if OPENAI_KEY else '測試摘要（中文）'
    summary_en = summarize(transcript, 'en') if OPENAI_KEY else 'Test summary (English).'

    # 5. Keywords
    keywords_zh = extract_keywords(transcript, 'zh')
    keywords_en = extract_keywords(transcript, 'en')

    # 6. Emotion
    emotion = classify_emotion(transcript)
    
    # 7. Titles (both languages)
    titles = generate_titles(transcript, lang)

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