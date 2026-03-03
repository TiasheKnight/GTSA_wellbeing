import os
from processor_gemini import process

path = 'static/audio/58f7fa30-a710-4f0d-9d4d-2be2a45e810e.webm'
print('cwd', os.getcwd())
print('exists', os.path.exists(path))
out = process(path,'en')
print('type', type(out))
print('out', out)
