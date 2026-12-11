"""Long reference cases for tests/test_tokenizer.cpp: chat-shaped prompts of repository text (code, notes, scripts)
with the template's special tokens between the messages, up to ~1.2 MB, encoded by HF `tokenizers`.

  python3 tests/reference/tok_ref_long.py <tokenizer.json> <out.json> [repo root = .] [bytes of the longest case]
"""
import glob, json, os, random, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
root = sys.argv[3] if len(sys.argv) > 3 else "."
target = int(sys.argv[4]) if len(sys.argv) > 4 else 1200000
random.seed(1)
files = sorted(glob.glob(os.path.join(root, "src/**/*.cpp"), recursive=True) +
               glob.glob(os.path.join(root, "src/**/*.h"), recursive=True) + glob.glob(os.path.join(root, "*.md")) +
               glob.glob(os.path.join(root, "scripts/*.sh")))
blobs = [open(f, encoding="utf-8", errors="ignore").read() for f in files]
extra = ["中文测试：你好，世界！DeepSeek模型。日本語のテキスト、カタカナ、ひらがな。\n",
         "Emoji 😀🚀 café naïve Ünïcödé — Привет, мир! Ελληνικά العربية עברית\n",
         "1234567890 3.14159 2026-11-21 0x7fff_ffff 1e-9 ١٢٣ １２３\n", "   \n\n\t\t  \r\n   trailing   \n",
         "<not a token> <|x|> <｜User <think </think>\n"]

def message(n):
    out = []
    size = 0
    while size < n:
        b = random.choice(blobs)
        o = random.randrange(max(1, len(b) - 4000))
        piece = b[o:o + random.randint(200, 4000)]
        if random.random() < 0.2: piece += random.choice(extra)
        out.append(piece)
        size += len(piece.encode())
    return "".join(out)

def chat(n, turn):
    t = "<｜begin▁of▁sentence｜>" + message(min(n // 8, 30000))
    while len(t.encode()) < n:
        t += "<｜User｜>" + message(random.randint(50, turn))
        t += "<｜Assistant｜><think>" + message(random.randint(50, turn // 4)) + "</think>"
        t += message(random.randint(50, turn // 2))
        if random.random() < 0.5:
            t += "\n\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
            t += json.dumps({"name": "read", "arguments": {"path": random.choice(files)}})
            t += "<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜><｜User｜><tool_result>"
            t += message(random.randint(200, turn * 2)) + "</tool_result>"
        else:
            t += "<｜end▁of▁sentence｜>"
    return t + "<｜User｜>next<｜Assistant｜><think>\n"

texts = [chat(target, 20000), chat(target // 4, 4000), chat(60000, 800), message(150000), message(20000)]
cases = []
for t in texts:
    ids = tok.encode(t, add_special_tokens=False).ids
    cases.append({"text": t, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)})
    print(f"{len(t.encode())} bytes, {len(ids)} tokens", file=sys.stderr)
json.dump(cases, open(sys.argv[2], "w"), ensure_ascii=False)
