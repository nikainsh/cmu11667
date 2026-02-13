import unicodedata

from tokenizer.bpe import UnicodeBPETokenizer


def visualize_bytes(b: bytes):
    return "".join(
        ch
        for ch in b.decode("utf-8", errors="replace")
        if unicodedata.category(ch)[0] != "C"
    )


english_tokenizer = UnicodeBPETokenizer.from_config("../../data/english-tokenizer.json")
for b in english_tokenizer.vocab[256:]:
    print(f"bytes: {b} <-> token: <{visualize_bytes(b)}>")
    
#由于分词器只反映统计信息，有可能将反复出现的网址、证件号码等学习成一个token，从而造成隐私泄露
