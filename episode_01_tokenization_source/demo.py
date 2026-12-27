"""Inspect a tokenizer without loading any model weights.
Install: python -m pip install tiktoken
Run: python demo.py
"""
import tiktoken

examples = ["hello world", "hello  world", "Hello world!", "你好，世界", "🧠", "2 + 2 = 4"]

for encoding in ("cl100k_base", "gpt2"):
    enc = tiktoken.get_encoding(encoding)
    print(f"\n=== {encoding} ===")
    for text in examples:
        ids = enc.encode(text)
        print(f"Input: {text!r}")
        print(f"IDs: {ids}")
        print(f"Pieces: {[enc.decode_single_token_bytes(i) for i in ids]}")
        print(f"Decoded: {enc.decode(ids)!r}")
        print(f"Count: {len(ids)}\n")

assert tiktoken.get_encoding("cl100k_base").encode("hello world") == [15339, 1917]
assert tiktoken.get_encoding("gpt2").encode("hello world") == [31373, 995]
