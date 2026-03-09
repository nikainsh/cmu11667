import argparse
from bs4 import BeautifulSoup
import re
import requests
import json
from utils import  read_warc_file, read_wet_file
from datasets import load_dataset
from typing import Set, Dict
import string
import chardet

def retrieve_bad_words() -> set[str]:
    """Helper function - that reads a list of bad words from a file and returns them as a set.
    Returns:
        Set[str]: A set containing lowercase bad words.
    """
    with open('./bad_word_list.txt', 'r') as file:
        records = file.read().strip().split('\n')
        bad_words = [record.lower() for record in records]
        return set(bad_words)


def html_to_text(html: str) -> str:
    """Converts HTML content to plain text..
    Args:
        html (bytes): HTML content as bytes.
    Returns:
        str: Plain text extracted from HTML.
    """
    #先将html从bytes转换成str，也就是解码过程
    if isinstance(html, bytes):
        encoding = chardet.detect(html)['encoding']
        if encoding is None:
            encoding = "utf-8"
        html = html.decode(encoding=encoding, errors="ignore")
    #解析
    soup = BeautifulSoup(html, "html.parser")
    #删除无用标签
    for tag in soup(["script", "style"]):
        tag.decompose()
    #提取文本
    text = soup.get_text(separator="\n")
    #合并空行
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = text.strip()
    return text

def replace_pii(text: str) -> str:
    """Masks personally identifiable information (PII) from text with the specified masking formats.
    Args: 
        text (str): Candidate text.
    Returns:
        str: Text with PII obfuscated.
    """
    #学习了正则的使用：python中re这个库
    ssn_pattern = r"\b\d{3}-\d{2}-\d{4}" #r代表raw，表示完全的原始字符串
    def ssn_mask(match):
        return re.sub(r'\d', 'X', match.group()) #sub是替换函数
    text = re.sub(ssn_pattern, ssn_mask, text)
    phone_pattern = r'\+1\d{10}\b'
    def phone_mask(match):
        return re.sub(r'\d', 'X', match.group())
    text = re.sub(phone_pattern, phone_mask, text)
    return text
    

def clean_text(text: str) -> str:
    """Removes substrings identified as low-quality according to alphanumeric, whitespace and valid document checks.  
    Args:
        text (str): document to process.
    Returns:
        str: cleaned document
    """
    if not isinstance(text, str):
        return ""
    text = text.encode(encoding="utf-8", errors="ignore").decode(encoding="utf-8", errors="ignore")
    paragraphs = text.split('\n')
    cleaned_paragraphs = []
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if not any(c in string.punctuation for c in paragraph):
            continue
        '''continue_c, cal = 0, 0
        for c in paragraph:
            if c.isalnum():
                cal += 1
            else:
                continue_c, cal = max(continue_c, cal), 0
        continue_c = max(continue_c, cal)
        if continue_c > 100:
            continue'''
        continue_c = re.findall(r'[A-Za-z0-9]+', paragraph) #正则表达式中：+代表至少一次，*代表任意次数，？代表0或1次
        flag = False
        for c in continue_c:
            if len(c) > 100:
                flag = True
                break
        if flag:
            continue
        cleaned_paragraphs.append(paragraph)
    return '\n'.join(cleaned_paragraphs)
    

def heuristic_quality_filter(text: str) -> bool:
    """Rejects documents based on the presence of bad words and punctuation.
    Args:
        text (str): document to check
    Returns:
        bool: returns True if the document passes the filters, False otherwise.
    """
    #判断是否完全为空白  strip函数将去掉所有空格、换行符、tab
    if not text.strip():
        return False
    #判断是否含有违禁词
    bad_words_set = retrieve_bad_words()
    words = text.lower().split() #split函数返回一个list，默认按空格、换行符分割
    for word in words:
        if word in bad_words_set:
            return False
    #判断是否至少有一个标点符号
    if not any(c in string.punctuation for c in text):
        return False
    #判断文本是否有实际意义，是否属于正常文本
    valid_c = 0
    for c in text:
        if c.isalnum() or c in string.punctuation or c.isspace():
            valid_c += 1
    if len(text) == 0:
        return False
    if valid_c/len(text) < 0.8:
        return False
    return True
    

def deduplicate_texts(texts: list[str]) -> list[str]:
    """Deduplicates text by removing duplicate sentences.
    Args:
        text (str): Text to deduplicate.
    Returns:
        str: Deduplicated text. Implemented a simple Jacard similarity based deduplication. 
    """
    def jacard(a, b):
        set_a = set(a.lower().split())
        set_b = set(b.lower().split())
        if set_a is None and set_b is None:
            return 1.0
        return len(set_a & set_b) / len(set_a | set_b)
    res = []
    for text1 in texts:
        flag = False
        for text2 in res:
            if jacard(text1, text2) > 0.75:
                flag = True
                break
        if not flag:
            res.append(text1)
    return res


if __name__ == '__main__' :
    parser = argparse.ArgumentParser()
    parser.add_argument('--fname', type = str,  default = '', help = 'Specify the path for your warc file.')
    parser.add_argument('--dfname', type = str,  default = '', help = 'Specify the path where you stored topic_dataset.json')
    parser.add_argument('--num_records', type = int,  default=30, help = 'Specify the number of records you want to parse (only used for debugging with smaller sets)')
    # parser.add_argument('--wet_name', type = str, default = '', help = 'Specify the path for your wet file.')
    args = parser.parse_args()

    if args.fname:
        seen = 0
        passes = 0
        for url, html_text in read_warc_file(args.fname, args.num_records):
            seen += 1
            print("Before HTML to text: ", html_text)
            text = html_to_text(html_text)
            print("\n\n\nAfter HTML to text: ", text)
            cleaned_text = clean_text(text)
            print("After cleaning: ", cleaned_text)
            cleaned_nopii_text = replace_pii(cleaned_text)
            print("After PII removal: ", cleaned_nopii_text)
            passes_check = heuristic_quality_filter(cleaned_nopii_text)
            print(url)
            print("Passes heuristic quality filter:", passes_check)
            if passes_check:
                passes += 1
                #print(cleaned_nopii_text)
                #print("\n\n")
        print(f"{passes} passed out of {seen} records processed.")
        # seen = 6368,passes = 5756,filter rate = 9.6%

    if args.dfname:
        with open(args.dfname, 'r') as f:
            raw_texts = json.load(f)
        raw_texts = [item['text'] for item in raw_texts['data']]
        deduplicated_texts = deduplicate_texts(raw_texts)
        # 使用雅卡尔相似度近似匹配算法，阈值=0.75时将删去36个句子
        
    else:
        print("Usage: python homework.py --fname data.warc")