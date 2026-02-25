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
            'summary_zh': '這是一段關於在困境中尋找希望的故事。講述者分享了面對工作壓力和人際關係挫折時的內心掙扎，以及如何透過冥想和自我對話，一步步走出陰霾，找到生活的意義和前進的動力。',
            'summary_en': 'A story about finding hope in difficult times. The storyteller shares their inner struggles when facing work pressure and relationship setbacks, and how they gradually emerged from the darkness through meditation and self-dialogue, finding meaning and motivation in life.',
            'transcript_original': '有時候我會在深夜裡醒來，想起那些曾經讓我痛苦的事情。但慢慢地，我學會了接受。不是遺忘，而是與它們共處。每一個傷口都是成長的印記。',
            'translation_zh': '有時候我會在深夜裡醒來，想起那些曾經讓我痛苦的事情。但慢慢地，我學會了接受。不是遺忘，而是與它們共處。每一個傷口都是成長的印記。',
            'translation_en': 'Sometimes I wake up in the middle of the night, remembering things that once caused me pain. But slowly, I learned to accept them. Not forget, but coexist. Every wound is a mark of growth.',
            'keywords_zh': '希望,勇氣,療癒',
            'keywords_en': 'hope,courage,healing',
            'emotion': 'healing',
            'duration': 187,
            'recording_language': 'zh'
        },
        {
            'title': 'The Night I Found My Voice',
            'title_zh': '我找到我的聲音的那個晚上',
            'title_en': 'The Night I Found My Voice',
            'summary_zh': '一位年輕女性分享了她克服社交焦慮的旅程。從害怕開口說話，到終於在一次重要的演講中找到自己的聲音，這個故事充滿了溫暖和力量。',
            'summary_en': 'A young woman shares her journey of overcoming social anxiety. From being afraid to speak up, to finally finding her voice during an important presentation, this story is filled with warmth and strength.',
            'transcript_original': 'I remember standing there, my hands trembling, my heart racing. But something inside me said: you have a story worth telling. And so I spoke.',
            'translation_zh': '我記得當時站在那裡，雙手顫抖，心跳加速。但內心有個聲音告訴我：你有一個值得講述的故事。於是我開口了。',
            'translation_en': 'I remember standing there, my hands trembling, my heart racing. But something inside me said: you have a story worth telling. And so I spoke.',
            'keywords_zh': '焦慮,突破,自信',
            'keywords_en': 'anxiety,breakthrough,confidence',
            'emotion': 'anxiety',
            'duration': 243,
            'recording_language': 'en'
        },
        {
            'title': '與孤獨共處的日子',
            'title_zh': '與孤獨共處的日子',
            'title_en': 'Days of Coexisting with Loneliness',
            'summary_zh': '一段深夜的獨白，講述者回憶起疫情期間獨自生活的孤獨感。但在這段時光中，他也學會了與自己相處，發現了內心深處一直被忽略的聲音。',
            'summary_en': 'A late-night monologue where the storyteller recalls the loneliness of living alone during the pandemic. But during this time, they also learned to be comfortable with themselves, discovering inner voices that had long been ignored.',
            'transcript_original': '房間很安靜，只有時鐘的滴答聲。起初我很害怕這種寂靜，但漸漸地，我開始在這片寂靜中聽到自己的心跳。',
            'translation_zh': '房間很安靜，只有時鐘的滴答聲。起初我很害怕這種寂靜，但漸漸地，我開始在這片寂靜中聽到自己的心跳。',
            'translation_en': 'The room was very quiet, with only the ticking of the clock. At first I was afraid of this silence, but gradually, I began to hear my own heartbeat in it.',
            'keywords_zh': '孤獨,內省,平靜',
            'keywords_en': 'loneliness,introspection,peace',
            'emotion': 'sadness',
            'duration': 156,
            'recording_language': 'zh'
        },
        {
            'title': 'Letting Go of Anger',
            'title_zh': '放下憤怒',
            'title_en': 'Letting Go of Anger',
            'summary_zh': '一位父親分享了他學會放下憤怒的故事。當他終於能夠原諒傷害過他的人時，他發現自己也獲得了自由。',
            'summary_en': 'A father shares his story of learning to let go of anger. When he finally managed to forgive those who had hurt him, he discovered that he too had found freedom.',
            'transcript_original': 'For years, I carried this weight. This burning anger that consumed me. But holding onto it was only hurting myself. The day I chose to let go was the day I truly started living.',
            'translation_zh': '多年來，我一直背負著這個重擔。這種灼熱的憤怒在吞噬著我。但緊抓不放只會傷害自己。我選擇放下的那一天，才是我真正開始生活的日子。',
            'translation_en': 'For years, I carried this weight. This burning anger that consumed me. But holding onto it was only hurting myself. The day I chose to let go was the day I truly started living.',
            'keywords_zh': '憤怒,原諒,自由',
            'keywords_en': 'anger,forgiveness,freedom',
            'emotion': 'anger',
            'duration': 198,
            'recording_language': 'en'
        },
        {
            'title': '找不到答案的問題',
            'title_zh': '找不到答案的問題',
            'title_en': 'Questions Without Answers',
            'summary_zh': '面對人生的困惑，講述者分享了自己在職業選擇和人生方向上的迷茫。有時候，接受沒有標準答案這件事，本身就是一種答案。',
            'summary_en': 'Facing confusion in life, the storyteller shares their struggles with career choices and life direction. Sometimes, accepting that there is no standard answer is itself an answer.',
            'transcript_original': '我不知道該往哪裡走。每條路看起來都一樣遙遠，一樣不確定。但也許，重要的不是終點，而是願意踏出第一步。',
            'translation_zh': '我不知道該往哪裡走。每條路看起來都一樣遙遠，一樣不確定。但也許，重要的不是終點，而是願意踏出第一步。',
            'translation_en': 'I don\'t know which way to go. Every path seems equally distant, equally uncertain. But perhaps, what matters is not the destination, but the willingness to take that first step.',
            'keywords_zh': '困惑,選擇,接納',
            'keywords_en': 'confusion,choice,acceptance',
            'emotion': 'confusion',
            'duration': 134,
            'recording_language': 'zh'
        },
        {
            'title': 'When Dreams Keep Failing',
            'title_zh': '當夢想一次次失敗',
            'title_en': 'When Dreams Keep Failing',
            'summary_zh': '一位創業者講述了連續三次創業失敗後的心路歷程。挫折讓他學會了謙卑，也讓他明白成功從來不是一蹴而就的。',
            'summary_en': 'An entrepreneur tells the story of their journey after three consecutive business failures. These setbacks taught them humility and helped them understand that success is never achieved overnight.',
            'transcript_original': 'Three times I tried. Three times I failed. People said I should give up. But every failure taught me something I couldn\'t have learned any other way.',
            'translation_zh': '我嘗試了三次，失敗了三次。人們說我應該放棄。但每一次失敗都教會了我用其他方式學不到的東西。',
            'translation_en': 'Three times I tried. Three times I failed. People said I should give up. But every failure taught me something I couldn\'t have learned any other way.',
            'keywords_zh': '挫折,堅持,成長',
            'keywords_en': 'frustration,perseverance,growth',
            'emotion': 'frustration',
            'duration': 267,
            'recording_language': 'en'
        }
    ]

    # Insert stories
    for i, story in enumerate(stories):
        story_id = str(uuid.uuid4())
        created_at = datetime.now() - timedelta(days=random.randint(1, 30), hours=random.randint(0, 23))

        c.execute('''
            INSERT INTO stories (
                id, created_at, status, audio_url, duration, recording_language,
                title, title_zh, title_en, summary_zh, summary_en, transcript_original,
                translation_zh, translation_en, keywords_zh, keywords_en,
                emotion, moderation_flags, resonate_count
            ) VALUES (?, ?, 'PUBLISHED', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            story_id,
            created_at.isoformat(),
            '/static/audio/sample.webm',  # Placeholder
            story['duration'],
            story['recording_language'],
            story['title'],
            story['title_zh'],
            story['title_en'],
            story['summary_zh'],
            story['summary_en'],
            story['transcript_original'],
            story['translation_zh'],
            story['translation_en'],
            story['keywords_zh'],
            story['keywords_en'],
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
