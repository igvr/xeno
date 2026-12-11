"""Reference cases for tests/test_tokenizer.cpp: fixed texts (whitespace, numbers, code, CJK, emoji, accents, special
tokens, chat markup) and 200 random strings, encoded and decoded by HF `tokenizers`.

  python3 tests/reference/tok_ref.py <tokenizer.json> <out.json>

out.json: [{"text", "ids", "decoded"}, ...]. For the DeepSeek-V4.1 tokenizer: tests/data/tokenizer_cases.json.
"""
import json, sys, random
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
texts = [
  "Hello, world!", "  leading spaces and   multiple   gaps  ", "Numbers 1234567 and 3.14159, 2026-10-11.",
  "def f(x):\n    return x**2  # comment\n\n\tTabbed\r\nCRLF", "中文测试：你好，世界！DeepSeek模型。", "日本語のテキスト、カタカナ、ひらがな。",
  "Emoji 😀🚀 and accents: café naïve résumé Ünïcödé", "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>",
  "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n", "it's they're we'll I'd", "x"*500, " "*100,
  "URL https://example.com/a?b=c&d=e#f and email a.b@c.org", "Mixed123abc456DEF!!!???...",
  "Привет, мир! Ελληνικά. العربية. עברית.",
]
random.seed(0)
alphabet = "abcdefghijklmnopqrstuvwxyz ABCDEFG0123456789.,;:!?'\"()[]{}\n\t-_=+*/\\中文日本語😀éü"
for _ in range(200):
    texts.append("".join(random.choice(alphabet) for _ in range(random.randint(1, 120))))
cases = []
for t in texts:
    ids = tok.encode(t, add_special_tokens=False).ids
    cases.append({"text": t, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)})
json.dump(cases, open(sys.argv[2], "w"), ensure_ascii=False)
