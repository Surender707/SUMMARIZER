from transformers import pipeline

summarizer = pipeline("summarization", model="t5-small")

long_article = """
The James Webb Space Telescope (JWST) has captured stunning new images of the Pillars of Creation, 
a stellar nursery located 6,500 light-years away in the Eagle Nebula. 
The images, taken in near-infrared light, pierce through the obscuring dust clouds, 
revealing hundreds of newly formed stars that were previously invisible. 
Scientists are hopeful that the data collected by Webb will provide unprecedented insights 
into the processes of star formation, including how stars gather mass from their surrounding 
gas and dust clouds and how they eventually emerge from their cosmic cocoons.
"""

word_count = len(long_article.split())

min_len = int(word_count * 0.3)
max_len = int(word_count * 0.5)

summary = summarizer(long_article, max_length=max_len, min_length=min_len, do_sample=False)

print("--- Generated Summary ---")
print(summary[0]['summary_text'])