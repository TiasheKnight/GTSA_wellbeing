How to run the local worker (install deps first):

Run the FastAPI worker:
```
pip install -r requirements.txt
# optionally add --extra-index-url or use torch-specific install for your platform
```

Test the worker:
```
uvicorn worker_api:app --reload --port 8001
```

Notes and next options:
```
curl -X POST "http://127.0.0.1:8001/process" -H "Content-Type: application/json" -d "{\"text\":\"I feel overwhelmed with exams and anxious about my future...\"}"
```

Flan-T5-small is CPU-friendly but may still be slow on large transcripts; chunking is recommended for 5-minute recordings.


you'll need ffprobe installed:

macOS: brew install ffmpeg
Linux: sudo apt install ffmpeg (or your package manager)
Windows: Download from ffmpeg.org and add to PATH, or use choco install ffmpeg if you have Chocolatey

'admin@treehole.app', generate_password_hash('admin123')