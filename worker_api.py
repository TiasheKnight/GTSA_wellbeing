from fastapi import FastAPI
from pydantic import BaseModel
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
