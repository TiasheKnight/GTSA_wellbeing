"""
Seed script to populate the database with demo stories
"""

import sqlite3
import uuid
import json
from datetime import datetime, timedelta
import random

def seed_database():
    conn = sqlite3.connect('tree_hole.db')
    c = conn.cursor()

    # Sample stories
    stories = [
        {
            'title': '在黑暗中尋找光',
            'title_zh': '在黑暗中尋找光',
            'title_en': 'Finding Light in Darkness',
'summary_zh': '',
            'summary_en': '',
            'transcript_original': '有時候我會在深夜裡醒來，想起那些曾經讓我痛苦的事情。但慢慢地，我學會了接受。不是遺忘，而是與它們共處。每一個傷口都是成長的印記。',
            'translation_zh': '有時候我會在深夜裡醒來，想起那些曾經讓我痛苦的事情。但慢慢地，我學會了接受。不是遺忘，而是與它們共處。每一個傷口都是成長的印記。',
            'translation_en': 'Sometimes I wake up in the middle of the night, remembering things that once caused me pain. But slowly, I learned to accept them. Not forget, but coexist. Every wound is a mark of growth.',
                        'emotion': 'healing',
            'recording_language': 'zh'
        },
        {
            'title': 'The Night I Found My Voice',
            'title_zh': '我找到我的聲音的那個晚上',
            'title_en': 'The Night I Found My Voice',
            'summary_zh': '',
            'summary_en': '',
            'transcript_original': 'I remember standing there, my hands trembling, my heart racing. But something inside me said: you have a story worth telling. And so I spoke.',
            'translation_zh': '我記得當時站在那裡，雙手顫抖，心跳加速。但內心有個聲音告訴我：你有一個值得講述的故事。於是我開口了。',
            'translation_en': 'I remember standing there, my hands trembling, my heart racing. But something inside me said: you have a story worth telling. And so I spoke.',
                        'emotion': 'anxiety',
            'recording_language': 'en'
        },
        {
            'title': '與孤獨共處的日子',
            'title_zh': '與孤獨共處的日子',
            'title_en': 'Days of Coexisting with Loneliness',
            'summary_zh': '',
            'summary_en': '',
            'transcript_original': '房間很安靜，只有時鐘的滴答聲。起初我很害怕這種寂靜，但漸漸地，我開始在這片寂靜中聽到自己的心跳。',
            'translation_zh': '房間很安靜，只有時鐘的滴答聲。起初我很害怕這種寂靜，但漸漸地，我開始在這片寂靜中聽到自己的心跳。',
            'translation_en': 'The room was very quiet, with only the ticking of the clock. At first I was afraid of this silence, but gradually, I began to hear my own heartbeat in it.',
                        'emotion': 'sadness',
            'recording_language': 'zh'
        },
        {
            'title': 'Letting Go of Anger',
            'title_zh': '放下憤怒',
            'title_en': 'Letting Go of Anger',
            'summary_zh': '',
            'summary_en': '',
            'transcript_original': 'For years, I carried this weight. This burning anger that consumed me. But holding onto it was only hurting myself. The day I chose to let go was the day I truly started living.',
            'translation_zh': '多年來，我一直背負著這個重擔。這種灼熱的憤怒在吞噬著我。但緊抓不放只會傷害自己。我選擇放下的那一天，才是我真正開始生活的日子。',
            'translation_en': 'For years, I carried this weight. This burning anger that consumed me. But holding onto it was only hurting myself. The day I chose to let go was the day I truly started living.',
                        'emotion': 'anger',
            'recording_language': 'en'
        },
        {
            'title': '找不到答案的問題',
            'title_zh': '找不到答案的問題',
            'title_en': 'Questions Without Answers',
            'summary_zh': '',
            'summary_en': '',
            'transcript_original': '我不知道該往哪裡走。每條路看起來都一樣遙遠，一樣不確定。但也許，重要的不是終點，而是願意踏出第一步。',
            'translation_zh': '我不知道該往哪裡走。每條路看起來都一樣遙遠，一樣不確定。但也許，重要的不是終點，而是願意踏出第一步。',
            'translation_en': 'I don\'t know which way to go. Every path seems equally distant, equally uncertain. But perhaps, what matters is not the destination, but the willingness to take that first step.',
                        'emotion': 'confusion',
            'recording_language': 'zh'
        },
        {
            'title': 'When Dreams Keep Failing',
            'title_zh': '當夢想一次次失敗',
            'title_en': 'When Dreams Keep Failing',
            'summary_zh': '',
            'summary_en': '',
            'transcript_original': 'Three times I tried. Three times I failed. People said I should give up. But every failure taught me something I couldn\'t have learned any other way.',
            'translation_zh': '我嘗試了三次，失敗了三次。人們說我應該放棄。但每一次失敗都教會了我用其他方式學不到的東西。',
            'translation_en': 'Three times I tried. Three times I failed. People said I should give up. But every failure taught me something I couldn\'t have learned any other way.',
                        'emotion': 'frustration',
            'recording_language': 'en'
        }
    ]

    # Insert stories
    for i, story in enumerate(stories):
        story_id = str(uuid.uuid4())
        created_at = datetime.now() - timedelta(days=random.randint(1, 30), hours=random.randint(0, 23))

        c.execute('''
            INSERT INTO stories (
                id, created_at, status, audio_url, recording_language,
                title, title_zh, title_en, transcript_original,
                translation_zh, translation_en,
                emotion, moderation_flags, resonate_count
            ) VALUES (?, ?, 'PUBLISHED', ?, ?,  ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            story_id,
            created_at.isoformat(),
            '/static/audio/sample.webm',  # Placeholder
            story['recording_language'],
            story['title'],
            story['title_zh'],
            story['title_en'],
            story['transcript_original'],
            story['translation_zh'],
            story['translation_en'],
            story['emotion'],
            json.dumps({'pii': False, 'abuse': False}),
            random.randint(0, 15)
        ))

        # Add consent record
        c.execute('''
            INSERT INTO consent (story_id, consent_version, accepted_at)
            VALUES (?, '1.0', ?)
        ''', (story_id, created_at.isoformat()))

    conn.commit()
    conn.close()
    print(f"Seeded {len(stories)} demo stories successfully!")

if __name__ == '__main__':
    seed_database()
