from fastapi import FastAPI
from pydantic import BaseModel
import os
# select backend for transcript processing
if os.environ.get('USE_GEMINI'):
    # from processor_gemini import process_transcript
    from processor_gemini import process_transcript
else:
    from processor import process_transcript

app = FastAPI()


class TranscriptInput(BaseModel):
    text: str


@app.post("/process")
async def process(input: TranscriptInput):
    result = process_transcript(input.text)
    return result


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8001, reload=True)
