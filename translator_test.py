# from transformers import MarianMTModel, MarianTokenizer

# # English -> Traditional Chinese
# model_name_en2zh = "Helsinki-NLP/opus-mt-en-zh"
# tokenizer_en2zh = MarianTokenizer.from_pretrained(model_name_en2zh)
# model_en2zh = MarianMTModel.from_pretrained(model_name_en2zh)

# def translate_to_traditional_chinese(text: str) -> str:
#     inputs = tokenizer_en2zh([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model_en2zh.generate(**inputs, max_new_tokens=128)
#     return tokenizer_en2zh.decode(outputs[0], skip_special_tokens=True)


# # Traditional Chinese -> English
# model_name_zh2en = "Helsinki-NLP/opus-mt-zh-en"
# tokenizer_zh2en = MarianTokenizer.from_pretrained(model_name_zh2en)
# model_zh2en = MarianMTModel.from_pretrained(model_name_zh2en)

# def translate_to_english(text: str) -> str:
#     inputs = tokenizer_zh2en([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model_zh2en.generate(**inputs, max_new_tokens=128)
#     return tokenizer_zh2en.decode(outputs[0], skip_special_tokens=True)

# #___________________________
#___________________________

from deep_translator import GoogleTranslator

def translate_to_traditional_chinese(text: str) -> str:
    return GoogleTranslator(source='en', target='zh-TW').translate(text)

def translate_to_english(text: str) -> str:
    return GoogleTranslator(source='zh-TW', target='en').translate(text)

# def translate_keywords_to_traditional_chinese(keywords_en: str) -> str:
#     words = [k.strip() for k in keywords_en.split(',') if k.strip()]
#     translated = [GoogleTranslator(source='en', target='zh-TW').translate(w) for w in words]
#     return ','.join(translated)

# def translate_to_traditional_chinese(text: str) -> str:
#     prompt = f"Translate the following text to Traditional Chinese, preserving meaning:\n\n{text}"
#     return flan_query(prompt)


# def translate_to_english(text: str) -> str:
#     prompt = f"Translate the following text to English, preserving meaning:\n\n{text}"
#     return flan_query(prompt)

#___________________________
#___________________________

# from transformers import MarianMTModel, MarianTokenizer

# # English -> Traditional Chinese
# model_name = "Helsinki-NLP/opus-mt-en-zh"
# tokenizer = MarianTokenizer.from_pretrained(model_name)
# model = MarianMTModel.from_pretrained(model_name)

# def translate_to_traditional_chinese(text: str) -> str:
#     inputs = tokenizer([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model.generate(**inputs, max_new_tokens=128)
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# # Chinese -> English
# model_name_en = "Helsinki-NLP/opus-mt-zh-en"
# tokenizer_en = MarianTokenizer.from_pretrained(model_name_en)
# model_en = MarianMTModel.from_pretrained(model_name_en)

# def translate_to_english(text: str) -> str:
#     inputs = tokenizer_en([text], return_tensors="pt", truncation=True, max_length=512)
#     outputs = model_en.generate(**inputs, max_new_tokens=128)
#     return tokenizer_en.decode(outputs[0],

# en_str = "Three times I tried. Three times I failed. People said I should give up. But every failure taught me something I couldn't have learned any other way."
# en_str = "a day,raining all day"
# ch_string =translate_to_traditional_chinese(en_str)
# print(ch_string)
ch_str = "我是奇惟我很開心可以在哥羅寧跟交換的生意年遇到GTSA的大家可以一起做一些有病的事情那一路第一次當活動就做到45人份連夜班"
en_string =translate_to_english(ch_str)
print(en_string)
import torch

if torch.cuda.is_available():
    print("CUDA is available. Using GPU.")

import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.backends.cudnn.version())