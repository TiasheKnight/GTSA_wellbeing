"""
樹洞 Tree Hole - Bilingual Wellbeing Storytelling Platform
A mobile-first anonymous audio storytelling web platform
"""

import os
from dotenv import load_dotenv
import uuid
import json
import time
import hmac
import hashlib
from datetime import datetime
from functools import wraps
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_from_directory, abort, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
from mutagen import File as MutagenFile

# translation utilities (only used for titles and transcripts)
from processor import translate_to_english, translate_to_traditional_chinese

# load .env file if present (SECRET_KEY, OPENAI_API_KEY, etc.)
load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'tree-hole-secret-key-change-in-production')
CORS(app, resources={r"/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"], "allow_headers": ["Content-Type"]}})

# Configuration
UPLOAD_FOLDER = 'static/audio'
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'webm', 'ogg', 'm4a'}
MAX_DURATION_SECONDS = 300  # 5 minutes
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
SIGNING_SECRET = os.environ.get('SIGNING_SECRET', app.secret_key)
SIGNED_URL_TTL = 60 * 60  # 1 hour

# Simple in-memory rate limiter: IP -> [timestamps]
SUBMISSION_LIMIT = 5  # submissions
SUBMISSION_WINDOW = 60 * 60  # seconds
_submission_log = {}

# Emotions mapping
EMOTIONS = {
    'sadness': {'zh': '悲傷', 'en': 'Sadness', 'color': '#5b7bb4'},
    'anger': {'zh': '憤怒', 'en': 'Anger', 'color': '#ce6068'},
    'anxiety': {'zh': '焦慮', 'en': 'Anxiety', 'color': '#d1ae61'},
    'confusion': {'zh': '困惑', 'en': 'Confusion', 'color': '#9a9aac'},
    'frustration': {'zh': '挫折', 'en': 'Frustration', 'color': '#b86676'},
    'healing': {'zh': '療癒', 'en': 'Healing', 'color': '#4aaa76'}
}

# Database setup
def get_db():
    conn = sqlite3.connect('tree_hole.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()

    # Stories table
    c.execute('''
        CREATE TABLE IF NOT EXISTS stories (
            id TEXT PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'UPLOADED',
            audio_url TEXT,
            duration REAL,
            recording_language TEXT,
            title TEXT,
            title_zh TEXT,
            title_en TEXT,
            summary_zh TEXT,
            summary_en TEXT,
            transcript_original TEXT,
            translation_zh TEXT,
            translation_en TEXT,
            keywords_zh TEXT,
            keywords_en TEXT,
            emotion TEXT,
            moderation_flags TEXT,
            resonate_count INTEGER DEFAULT 0
        )
    ''')

    # Consent table
    c.execute('''
        CREATE TABLE IF NOT EXISTS consent (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            story_id TEXT,
            consent_version TEXT,
            accepted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            ip_address TEXT,
            FOREIGN KEY (story_id) REFERENCES stories(id)
        )
    ''')

    # Admin table
    c.execute('''
        CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE,
            password_hash TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Create default admin if not exists
    c.execute('SELECT * FROM admins WHERE email = ?', ('admin@treehole.app',))
    if not c.fetchone():
        c.execute('INSERT INTO admins (email, password_hash) VALUES (?, ?)',
                  ('admin@treehole.app', generate_password_hash('admin123')))

    conn.commit()
    conn.close()

# Initialize database
init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_rate_limited(ip):
    now = time.time()
    entries = _submission_log.get(ip, [])
    # keep only recent
    entries = [t for t in entries if now - t < SUBMISSION_WINDOW]
    if len(entries) >= SUBMISSION_LIMIT:
        _submission_log[ip] = entries
        return True
    entries.append(now)
    _submission_log[ip] = entries
    return False

def get_audio_duration(path):
    """Extract audio duration using multiple methods (mutagen, ffprobe, or fallback)."""
    import subprocess
    
    # Method 1: Try Mutagen (works for mp3, m4a, ogg, etc.)
    try:
        audio = MutagenFile(path)
        if audio and hasattr(audio, 'info') and hasattr(audio.info, 'length'):
            length = getattr(audio.info, 'length', None)
            if length is not None:
                return float(length)
    except Exception:
        pass

    # Method 2: Try ffprobe (works for webm, wav, etc.)
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1:novalue=1', path],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:
        pass

    # Fallback: return None (will reject upload)
    return None

def generate_signed_token(path, expires):
    msg = f"{path}:{expires}".encode('utf-8')
    sig = hmac.new(SIGNING_SECRET.encode('utf-8'), msg, hashlib.sha256).hexdigest()
    return sig

def verify_signed_token(path, expires, token):
    if time.time() > int(expires):
        return False
    expected = generate_signed_token(path, expires)
    return hmac.compare_digest(expected, token)

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'admin_id' not in session:
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated_function

# ==================== PUBLIC ROUTES ====================

@app.route('/')
def index():
    """Homepage with story list"""
    page = request.args.get('page', 1, type=int)
    per_page = 9
    offset = (page - 1) * per_page
    lang = request.args.get('lang', 'en')

    conn = get_db()
    c = conn.cursor()

    # Get total count
    c.execute('SELECT COUNT(*) FROM stories WHERE status = "PUBLISHED"')
    total = c.fetchone()[0]

    # Get paginated stories
    c.execute('''
        SELECT * FROM stories
        WHERE status = "PUBLISHED"
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
    ''', (per_page, offset))
    stories = [dict(row) for row in c.fetchall()]

    conn.close()

    total_pages = (total + per_page - 1) // per_page

    return render_template('index.html',
                         stories=stories,
                         page=page,
                         total_pages=total_pages,
                         lang=lang,
                         emotions=EMOTIONS)

@app.route('/story/<story_id>')
def story_detail(story_id):
    """Story detail page"""
    lang = request.args.get('lang', 'zh')

    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM stories WHERE id = ? AND status = "PUBLISHED"', (story_id,))
    story = c.fetchone()
    conn.close()

    if not story:
        return redirect(url_for('index'))

    audio_src = None
    audio_url = story['audio_url']
    if audio_url:
        # Generate signed audio URL
        filename = os.path.basename(audio_url)
        # expiry timestamp
        expires = str(int(time.time() + SIGNED_URL_TTL))
        token = generate_signed_token(filename, expires)
        audio_src = url_for('audio_stream', story_id=story_id, filename=filename, expires=expires, token=token)

    return render_template('story_detail.html',
                         story=dict(story),
                         audio_src=audio_src,
                         lang=lang,
                         emotions=EMOTIONS)

@app.route('/random')
def random_story():
    """Get a random story"""
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT id FROM stories WHERE status = "PUBLISHED" ORDER BY RANDOM() LIMIT 1')
    story = c.fetchone()
    conn.close()

    if story:
        return redirect(url_for('story_detail', story_id=story['id'], lang=request.args.get('lang', 'zh')))
    return redirect(url_for('index'))

@app.route('/record')
def record():
    """Recording consent and submission page"""
    lang = request.args.get('lang', 'zh')
    return render_template('record.html', lang=lang, emotions=EMOTIONS)

@app.route('/submit', methods=['POST', 'OPTIONS'])
def submit_story():
    """Handle story submission"""
    # Handle preflight
    if request.method == 'OPTIONS':
        return '', 204
    
    try:
        # Debug: Log incoming request
        print(f"[SUBMIT] Received request from {request.remote_addr}")
        print(f"[SUBMIT] Form keys: {list(request.form.keys())}")
        print(f"[SUBMIT] Files keys: {list(request.files.keys())}")
        
        # Check consent
        consent_data = request.form.get('consent')
        if not consent_data:
            print("[SUBMIT] ERROR: Consent field missing or empty")
            return jsonify({'error': 'Consent required'}), 400
        
        print(f"[SUBMIT] Consent received: {consent_data}")

        # Handle file upload
        if 'audio' not in request.files:
            print("[SUBMIT] ERROR: No audio file in request")
            return jsonify({'error': 'No audio file'}), 400

        file = request.files['audio']
        print(f"[SUBMIT] File received: {file.filename}")
        
        if file.filename == '':
            print("[SUBMIT] ERROR: Empty filename")
            return jsonify({'error': 'No selected file'}), 400

        if not allowed_file(file.filename):
            print(f"[SUBMIT] ERROR: File type not allowed: {file.filename}")
            return jsonify({'error': 'File type not allowed'}), 400

        # Generate unique ID
        story_id = str(uuid.uuid4())

        # Rate limit by IP
        if is_rate_limited(request.remote_addr):
            print(f"[SUBMIT] ERROR: Rate limit exceeded for IP {request.remote_addr}")
            return jsonify({'error': 'Too many submissions, try later'}), 429

        # Save file
        ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'webm'
        filename = secure_filename(f"{story_id}.{ext}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        print(f"[SUBMIT] Saving file to: {filepath}")
        file.save(filepath)

        # Server-side duration validation
        duration = get_audio_duration(filepath)
        print(f"[SUBMIT] Audio duration (server-side): {duration}")
        
        # If server-side detection fails, try to use client-side duration
        if duration is None:
            client_duration_str = request.form.get('duration', '0')
            print(f"[SUBMIT] Client-side duration string: {client_duration_str}")
            try:
                client_duration = float(client_duration_str)
                if client_duration > 0:
                    duration = client_duration
                    print(f"[SUBMIT] Using client-side duration: {duration}")
            except (ValueError, TypeError) as e:
                print(f"[SUBMIT] Failed to parse client duration: {e}")
        
        if duration is None or duration <= 0:
            # Could not determine duration - try to accept with a default
            print("[SUBMIT] WARNING: Could not determine duration, using file size heuristic")
            file_size = os.path.getsize(filepath)
            # WebM at ~50kbps per minute, estimate duration
            duration = max(5, (file_size / 50000))  # At least 5 seconds
            print(f"[SUBMIT] Estimated duration from file size: {duration}s")
        
        if duration > MAX_DURATION_SECONDS:
            print(f"[SUBMIT] ERROR: Audio too long ({duration}s > {MAX_DURATION_SECONDS}s)")
            try:
                os.remove(filepath)
            except Exception:
                pass
            return jsonify({'error': 'Audio too long (max 5 minutes)'}), 400

        # Get recording language
        recording_language = request.form.get('language', '')
        print(f"[SUBMIT] Recording language: {recording_language}")

        # Collect manual metadata from form
        title_input = (request.form.get('title') or '').strip() or None
        emotion = (request.form.get('emotion') or '').strip() or None

        print(f"[SUBMIT] Title: {title_input}, Emotion: {emotion}")

        # Validate required fields (cleanup saved file on failure)
        if not title_input:
            try:
                os.remove(filepath)
            except Exception:
                pass
            print("[SUBMIT] ERROR: Title missing")
            return jsonify({'error': 'Please provide a title'}), 400

        if recording_language not in ('zh', 'en'):
            try:
                os.remove(filepath)
            except Exception:
                pass
            print("[SUBMIT] ERROR: Invalid or missing language")
            return jsonify({'error': 'Please choose a recording language'}), 400

        if not emotion:
            try:
                os.remove(filepath)
            except Exception:
                pass
            print("[SUBMIT] ERROR: Emotion not selected")
            return jsonify({'error': 'Please choose an emotion'}), 400

        # derive bilingual titles using translator helpers
        title_zh = title_en = None
        if title_input:
            if recording_language == 'zh':
                title_zh = title_input
                title_en = translate_to_english(title_input)
            else:
                title_en = title_input
                title_zh = translate_to_traditional_chinese(title_input)
        title = title_input  # legacy column

        # Store in database (status PROCESSING; transcripts will be filled later)
        conn = get_db()
        c = conn.cursor()

        c.execute('''
            INSERT INTO stories (
                id, audio_url, recording_language, status, duration,
                title, title_zh, title_en, emotion
            )
            VALUES (?, ?, ?, 'PROCESSING', ?, ?, ?, ?, ?)
        ''', (
            story_id,
            f'/static/audio/{filename}',
            recording_language,
            duration,
            title,
            title_zh,
            title_en,
            emotion,
        ))

        # Store consent
        c.execute('''
            INSERT INTO consent (story_id, consent_version, ip_address)
            VALUES (?, ?, ?)
        ''', (story_id, '1.0', request.remote_addr))

        conn.commit()
        conn.close()

        # kick off background transcription/translation for audio
        process_story(story_id)

        print(f"[SUBMIT] Story {story_id} stored, processing started")
        return jsonify({'success': True, 'story_id': story_id})

    except Exception as e:
        print(f"[SUBMIT] EXCEPTION: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/submit_text', methods=['POST', 'OPTIONS'])
def submit_text_story():
    """Handle *written* story submission (no audio)."""
    # Handle preflight
    if request.method == 'OPTIONS':
        return '', 204

    try:
        data = request.get_json(silent=True) or {}

        consent_data = data.get('consent')
        if not consent_data:
            return jsonify({'error': 'Consent required'}), 400

        text = (data.get('text') or '').strip()
        if not text:
            return jsonify({'error': 'Story text is required'}), 400

        recording_language = data.get('language', 'zh')

        # Rate limit by IP
        if is_rate_limited(request.remote_addr):
            return jsonify({'error': 'Too many submissions, try later'}), 429

        # Generate unique ID
        story_id = str(uuid.uuid4())

        # Collect manual metadata
        title_input = (data.get('title') or '').strip() or None
        emotion = (data.get('emotion') or '').strip() or None

        # bilingual translation of title
        title_zh = title_en = None
        if title_input:
            if recording_language == 'zh':
                title_zh = title_input
                title_en = translate_to_english(title_input)
            else:
                title_en = title_input
                title_zh = translate_to_traditional_chinese(title_input)
        title = title_input

        # automatically generate translated transcripts from text
        if recording_language == 'zh':
            translation_zh = text
            translation_en = translate_to_english(text)
        else:
            translation_en = text
            translation_zh = translate_to_traditional_chinese(text)

        # Store in database (status PROCESSING so we can still send to background)
        conn = get_db()
        c = conn.cursor()

        c.execute(
            '''
            INSERT INTO stories (
                id, status, audio_url, duration, recording_language,
                transcript_original, title, title_zh, title_en, emotion,
                translation_zh, translation_en
            ) VALUES (?, 'PUBLISHED', NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                story_id,
                recording_language,
                text,
                title,
                title_zh,
                title_en,
                emotion,
                translation_zh,
                translation_en,
            ),
        )

        # Store consent
        c.execute(
            '''
            INSERT INTO consent (story_id, consent_version, ip_address)
            VALUES (?, ?, ?)
            ''',
            (story_id, '1.0', request.remote_addr),
        )

        conn.commit()
        conn.close()

        # no AI processing
        return jsonify({'success': True, 'story_id': story_id})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

def process_story(story_id):
    """Run whisper/translation on a story in the background."""
    import threading
    # choose processing backend based on environment flag
    if os.environ.get('USE_GEMINI'):
        from processor_gemini import process as ai_process, process_text as ai_process_text
    else:
        from processor import process as ai_process, process_text as ai_process_text

    def _background(task_id):
        conn = get_db()
        c = conn.cursor()
        c.execute('SELECT * FROM stories WHERE id = ?', (task_id,))
        story = c.fetchone()
        if not story:
            conn.close()
            return
        # sqlite3.Row doesn't support .get; convert to dict for convenience
        story = dict(story)

        # mark processing
        c.execute('UPDATE stories SET status = ? WHERE id = ?', ('PROCESSING', task_id))
        conn.commit()

        try:
            outputs = None
            if story['audio_url']:
                audio_rel = story['audio_url']
                filename = os.path.basename(audio_rel)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                print(f"[PROCESS] task {task_id}: running processor on file {file_path}")
                outputs = ai_process(file_path, story['recording_language'] or 'en')
                print(f"[PROCESS] task {task_id}: raw outputs: {outputs}")
                # if the processor returned a string instead of dict, try to parse
                if isinstance(outputs, str):
                    try:
                        outputs = json.loads(outputs)
                    except Exception:
                        print(f"[PROCESS] task {task_id}: could not parse outputs string into dict")
                        outputs = {}
            else:
                transcript_text = story['transcript_original'] or ''
                print(f"[PROCESS] task {task_id}: running processor on transcript (len={len(transcript_text)})")
                outputs = ai_process_text(transcript_text, story['recording_language'] or 'en')
                print(f"[PROCESS] task {task_id}: raw outputs: {outputs}")
                if isinstance(outputs, str):
                    try:
                        outputs = json.loads(outputs)
                    except Exception:
                        print(f"[PROCESS] task {task_id}: could not parse outputs string into dict")
                        outputs = {}

            # if title translations are missing, fill now
            title = story.get('title') or ''
            title_zh = story.get('title_zh')
            title_en = story.get('title_en')
            if not title_zh or not title_en:
                try:
                    if story['recording_language'] == 'zh':
                        title_zh = title
                        title_en = translate_to_english(title)
                    else:
                        title_en = title
                        title_zh = translate_to_traditional_chinese(title)
                except Exception as te:
                    print(f"[PROCESS] task {task_id}: title translation error {type(te).__name__}: {te}")
                    # leave whatever values we have (possibly empty)
                    title_zh = title_zh or ''
                    title_en = title_en or ''

            # update transcript/translation and (re)translated title
            c.execute('''
                UPDATE stories SET
                    status = ?,
                    title_zh = ?,
                    title_en = ?,
                    transcript_original = ?,
                    translation_zh = ?,
                    translation_en = ?
                WHERE id = ?
            ''', (
                'PUBLISHED',
                title_zh,
                title_en,
                outputs.get('transcript'),
                outputs.get('translation_zh'),
                outputs.get('translation_en'),
                task_id
            ))
            conn.commit()

        except Exception as e:
            # log exception for debugging
            print(f"[PROCESS] task {task_id}: EXCEPTION {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            c.execute('UPDATE stories SET status = ? WHERE id = ?', ('FAILED', task_id))
            conn.commit()
        finally:
            conn.close()

    thread = threading.Thread(target=_background, args=(story_id,), daemon=True)
    thread.start()

@app.route('/resonate/<story_id>', methods=['POST'])
def resonate(story_id):
    """Increment resonate count"""
    conn = get_db()
    c = conn.cursor()
    c.execute('UPDATE stories SET resonate_count = resonate_count + 1 WHERE id = ?', (story_id,))
    conn.commit()

    c.execute('SELECT resonate_count FROM stories WHERE id = ?', (story_id,))
    result = c.fetchone()
    conn.close()

    if result:
        return jsonify({'count': result['resonate_count']})
    return jsonify({'error': 'Story not found'}), 404

@app.route('/report/<story_id>', methods=['POST'])
def report_story(story_id):
    """Report a story for review"""
    try:
        data = request.get_json(silent=True) or {}
        reason = (data.get('reason') or '').strip()
        
        if not reason:
            return jsonify({'error': 'Report reason is required'}), 400
        
        conn = get_db()
        c = conn.cursor()
        
        # Check story exists
        c.execute('SELECT * FROM stories WHERE id = ?', (story_id,))
        story = c.fetchone()
        
        if not story:
            conn.close()
            return jsonify({'error': 'Story not found'}), 404
        
        # Set status to REVIEW and store reason in moderation_flags
        moderation = json.loads(story['moderation_flags'] or '{}')
        moderation['report_reason'] = reason
        moderation['reported_at'] = datetime.now().isoformat()
        
        c.execute('''
            UPDATE stories SET status = ?, moderation_flags = ?
            WHERE id = ?
        ''', ('REVIEW', json.dumps(moderation), story_id))
        
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': 'Story reported and unpublished for review'})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== ADMIN ROUTES ====================

@app.route('/admin')
def admin_redirect():
    return redirect(url_for('admin_login'))

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    """Admin login page"""
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        conn = get_db()
        c = conn.cursor()
        c.execute('SELECT * FROM admins WHERE email = ?', (email,))
        admin = c.fetchone()
        conn.close()

        if admin and check_password_hash(admin['password_hash'], password):
            session['admin_id'] = admin['id']
            session['admin_email'] = admin['email']
            return redirect(url_for('admin_dashboard'))

        return render_template('admin/login.html', error='Invalid credentials')

    return render_template('admin/login.html')

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_id', None)
    session.pop('admin_email', None)
    return redirect(url_for('admin_login'))

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    """Admin dashboard"""
    status_filter = request.args.get('status', '')

    conn = get_db()
    c = conn.cursor()

    if status_filter:
        c.execute('SELECT * FROM stories WHERE status = ? ORDER BY created_at DESC', (status_filter,))
    else:
        c.execute('SELECT * FROM stories ORDER BY created_at DESC')

    stories = [dict(row) for row in c.fetchall()]

    # Get counts
    c.execute('SELECT status, COUNT(*) as count FROM stories GROUP BY status')
    status_counts = {row['status']: row['count'] for row in c.fetchall()}

    conn.close()

    return render_template('admin/dashboard.html',
                         stories=stories,
                         status_counts=status_counts,
                         status_filter=status_filter,
                         emotions=EMOTIONS)

@app.route('/admin/story/<story_id>', methods=['GET', 'POST'])
@admin_required
def admin_story_edit(story_id):
    """Edit story details"""
    conn = get_db()
    c = conn.cursor()

    if request.method == 'POST':
        # allow the admin to edit each language separately; fall back to translation
        title_en = (request.form.get('title_en') or '').strip() or None
        title_zh = (request.form.get('title_zh') or '').strip() or None
        # if one side is missing, translate from the other
        if title_en and not title_zh:
            title_zh = translate_to_traditional_chinese(title_en)
        if title_zh and not title_en:
            title_en = translate_to_english(title_zh)
        # legacy title column keep whichever exists
        title = title_en or title_zh

        emotion = request.form.get('emotion')
        # allow manual transcripts and translations
        transcript_original = request.form.get('transcript_original')
        translation_zh = request.form.get('translation_zh')
        translation_en = request.form.get('translation_en')

        c.execute('''
            UPDATE stories SET
                title = ?,
                title_zh = ?,
                title_en = ?,
                emotion = ?,
                transcript_original = ?,
                translation_zh = ?,
                translation_en = ?
            WHERE id = ?
        ''', (title, title_zh, title_en, emotion,
              transcript_original, translation_zh, translation_en,
              story_id))

        conn.commit()
        return redirect(url_for('admin_dashboard'))

    c.execute('SELECT * FROM stories WHERE id = ?', (story_id,))
    story = c.fetchone()
    conn.close()

    if not story:
        return redirect(url_for('admin_dashboard'))

    return render_template('admin/edit.html', story=dict(story), emotions=EMOTIONS)

@app.route('/admin/story/<story_id>/publish', methods=['POST'])
@admin_required
def admin_publish(story_id):
    """Publish a story"""
    conn = get_db()
    c = conn.cursor()
    c.execute('UPDATE stories SET status = "PUBLISHED" WHERE id = ?', (story_id,))
    conn.commit()
    conn.close()
    return jsonify({'success': True})

@app.route('/admin/story/<story_id>/unpublish', methods=['POST'])
@admin_required
def admin_unpublish(story_id):
    """Unpublish a story"""
    conn = get_db()
    c = conn.cursor()
    c.execute('UPDATE stories SET status = "REMOVED" WHERE id = ?', (story_id,))
    conn.commit()
    conn.close()
    return jsonify({'success': True})

@app.route('/admin/story/<story_id>/remove', methods=['POST'])
@admin_required
def admin_remove(story_id):
    """Soft delete a story"""
    conn = get_db()
    c = conn.cursor()
    c.execute('UPDATE stories SET status = "REMOVED" WHERE id = ?', (story_id,))
    conn.commit()
    conn.close()
    return jsonify({'success': True})

@app.route('/admin/story/<story_id>/reprocess', methods=['POST'])
@admin_required
def admin_reprocess(story_id):
    """Reprocess a story's AI analysis (transcription, summarization, etc.)"""
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM stories WHERE id = ?', (story_id,))
    story = c.fetchone()
    conn.close()
    
    if not story:
        return jsonify({'error': 'Story not found'}), 404
    
    # Trigger background reprocessing
    process_story(story_id)
    
    return jsonify({'success': True, 'message': 'Reprocessing started'})
# Serve uploaded files
@app.route('/audio_stream/<story_id>/<filename>')
def audio_stream(story_id, filename):
    """Serve audio files via signed URL (temporary)."""
    expires = request.args.get('expires')
    token = request.args.get('token')

    if not expires or not token:
        abort(404)

    # Verify story exists and maps to filename
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM stories WHERE id = ?', (story_id,))
    story = c.fetchone()
    conn.close()

    if not story:
        abort(404)

    expected_filename = os.path.basename(story['audio_url'])
    if expected_filename != filename:
        abort(403)

    if not verify_signed_token(filename, expires, token):
        abort(403)

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(file_path):
        abort(404)

    # Use send_file to allow partial requests where supported
    return send_file(file_path, conditional=True)

# Backwards-compatible static route (not signed). Keep for local dev only.
@app.route('/static/audio/<filename>')
def serve_audio(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)
