"""Coding / cyber / reverse-engineering / terminal calibration set for DSV4.1 expert ranking (pass0 counts + tshare,
pass1 Hessians), in the recipe's token-file format: safetensors {tokens [T] int64,
offsets [R+1] int64}, V4.1 tokenizer, no random-id tail (use pass0 --skip-tail 0).

Everything a served request looks like is rendered with the checkpoint's own encoding/encoding.py (V4.1 chat format:
<｜System｜> + tool schemas, DSML tool calls, interleaved <think>, tool results merged into user turns), because the
routing of the template / DSML / tool-output tokens is part of what the ranking has to see.

Categories (share of calibration tokens; every row holds one category):
  terminal   Linux terminal agent trajectories (Nemotron-Terminal security / sysadmin / debugging / swe / file ops,
             OpenThoughts-Agent), terminus JSON turned into native bash tool calls + tool results
  swe        repository-editing agent trajectories (SWE-smith), shell / editor commands as tool calls
  code       source files, ALL languages of codeparrot/github-code-clean (sqrt-of-bytes language weights, C/C++/Rust/
             JS/TS/asm/shell/Python boosted) + local Rust crates (~/.cargo/registry); raw, or pasted into a user turn
  reasoning  competitive programming with long <think> and a C++17 answer (open-r1/codeforces-cots)
  re         reverse engineering: x86-64 asm -> source (decompile-bench), Ghidra pseudo-C -> source
             (decompile-ghidra-100k), objdump -M intel of local binaries as terminal tool output
  cyber      security Q&A (Trendyol cyber instruct), CVE analyses, vulnerable-vs-secure code (CyberNative)
  general    a small cosmopedia slice so experts serving plain prose are not ranked dead

Long documents contribute one 2048-token window: 20 % the conversation start (the system prompt + tool schemas are the
same text in every agent row, so more would rank template experts up), 80 % a random later window (served decode
happens deep in long agent contexts);
short ones are packed back to back, each starting with BOS. Eval rows come from documents held out by id hash.

  python -I recipe/calib/build.py --raw <raw dir> --ckpt <checkpoint> \
                     --out <calib dir> [--rows 1024] [--cols 2048] [--eval-rows 64]
"""
import argparse, collections, glob, hashlib, importlib.util, json, math, os, random, re, subprocess, sys
import pyarrow as pa, pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

SHARE = {"terminal": 22, "swe": 8, "code": 30, "reasoning": 8, "re": 12, "cyber": 14, "general": 6}
BOS, EOS = 0, 1

# ---------------------------------------------------------------- agent harness variants (system prompt + tools)
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}

BASH = fn("bash", "Execute a shell command in a persistent bash session on the user's Linux machine and return its "
          "stdout and stderr. Use for running programs, builds, tests, git, package managers and file inspection.",
          {"command": {"type": "string", "description": "The command to execute"},
           "timeout": {"type": "number", "description": "Timeout in seconds (default 120)"},
           "description": {"type": "string", "description": "Short description of what the command does"}},
          ["command"])
READ = fn("read_file", "Read a file from the filesystem. Returns lines prefixed with line numbers.",
          {"path": {"type": "string", "description": "Absolute path"},
           "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["path"])
EDIT = fn("edit_file", "Replace an exact string in a file. old_string must be unique in the file.",
          {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
          ["path", "old_string", "new_string"])
WRITE = fn("write_file", "Create or overwrite a file with the given content.",
           {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"])
GREP = fn("grep", "Search file contents with a regular expression (ripgrep).",
          {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"])
HARNESS = [
    ("You are an autonomous software engineering agent working in a Linux terminal. Solve the user's task by running "
     "commands; inspect before you change things, verify your work, and stop when the task is complete.", [BASH]),
    ("You are a coding agent. You help the user with software engineering tasks in their repository: reading code, "
     "fixing bugs, adding features, running tests. Be concise. Prefer the dedicated file tools over shell commands "
     "for reading and editing files.", [BASH, READ, EDIT, WRITE, GREP]),
    ("You are a senior security engineer and reverse engineer with shell access to an isolated analysis VM. Work "
     "methodically, explain findings, and keep a record of what you ran.", [BASH, READ, WRITE]),
]

def enc_mod(ckpt):
    spec = importlib.util.spec_from_file_location("dsv41_encoding", os.path.join(ckpt, "encoding", "encoding.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def hid(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)

def bash_turns(cmds, out, rng, i):
    """One assistant tool call running `cmds` (a shell snippet) and the tool result `out`."""
    cid = f"call_{i}_{rng.randrange(1 << 30):x}"
    args = {"command": cmds}
    if rng.random() < 0.3: args["timeout"] = rng.choice([30, 60, 120, 300])
    return cid, args, out

# ---------------------------------------------------------------- sources -> documents
# A document: {"cat", "id", "kind": "chat"|"text", "messages" or "text", "mode": thinking/chat}
THINK = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)

def terminus(conv, rng, src_id):
    """terminus-2 JSON trajectory -> native tool-call conversation."""
    u0 = conv[0]["content"]
    k = u0.find("Task Description:")
    if k < 0: return None
    task = u0[k + len("Task Description:"):]
    task = task.split("\nCurrent terminal state:")[0].strip()
    screen = u0.split("Current Terminal Screen:")[-1].strip() if "Current Terminal Screen:" in u0 else ""
    sysmsg, tools = HARNESS[0] if rng.random() < 0.6 else HARNESS[2]
    msgs = [{"role": "system", "content": sysmsg, "tools": tools},
            {"role": "user", "content": task + (f"\n\nThe terminal currently shows:\n{screen}" if screen else "")}]
    pending = None
    for j, m in enumerate(conv[1:], 1):
        c = m["content"]
        if m["role"] == "assistant":
            th = THINK.match(c)
            reasoning = th.group(1).strip() if th else ""
            body = c[th.end():] if th else c
            s, e = body.find("{"), body.rfind("}")
            try:
                js = json.loads(body[s:e + 1])
            except Exception:
                break
            cmds = "".join(x.get("keystrokes", "") for x in js.get("commands", []) if isinstance(x, dict))
            text = (js.get("analysis") or "").strip()
            if not reasoning: reasoning = (text + "\n\n" + (js.get("plan") or "")).strip(); text = ""
            if cmds.strip():
                cid, args, _ = bash_turns(cmds.rstrip("\n"), None, rng, j)
                msgs.append({"role": "assistant", "reasoning_content": reasoning, "content": "",
                             "tool_calls": [{"id": cid, "type": "function",
                                             "function": {"name": "bash", "arguments": json.dumps(args)}}]})
                pending = cid
            else:
                msgs.append({"role": "assistant", "reasoning_content": reasoning,
                             "content": text or (js.get("plan") or "Done.")})
                pending = None
                if js.get("task_complete"): break
        else:
            out = c.replace("New Terminal Output:\n", "", 1).replace("New Terminal Output:", "", 1).rstrip()
            if pending:
                msgs.append({"role": "tool", "tool_call_id": pending, "content": out})
                pending = None
            else:
                msgs.append({"role": "user", "content": c})
    if pending: msgs = msgs[:-1]
    if len(msgs) < 4: return None
    return {"cat": "terminal", "id": src_id, "kind": "chat", "messages": msgs, "mode": "thinking"}

FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.S)

def swe_smith(raw, rng, src_id):
    m = json.loads(raw)
    sysmsg, tools = HARNESS[1]
    msgs = [{"role": "system", "content": sysmsg, "tools": tools}]
    pending = None
    for j, x in enumerate(m):
        c = x.get("content")
        if isinstance(c, list): c = "\n".join(b.get("text", "") for b in c if isinstance(b, dict))
        c = c or ""
        if x["role"] == "system": continue
        if x["role"] == "assistant":
            blocks = list(FENCE.finditer(c))
            if blocks:
                b = blocks[-1]
                cid = f"call_{j}_{rng.randrange(1 << 30):x}"
                msgs.append({"role": "assistant", "reasoning_content": "", "content": c[:b.start()].strip(),
                             "tool_calls": [{"id": cid, "type": "function", "function": {
                                 "name": "bash", "arguments": json.dumps({"command": b.group(1).strip()})}}]})
                pending = cid
            else:
                msgs.append({"role": "assistant", "reasoning_content": "", "content": c.strip()}); pending = None
        else:
            if pending and j > 1:
                obs = c.split("OBSERVATION:\n", 1)[-1]
                msgs.append({"role": "tool", "tool_call_id": pending, "content": obs}); pending = None
            else:
                msgs.append({"role": "user", "content": c}); pending = None
    if pending: msgs = msgs[:-1]
    return {"cat": "swe", "id": src_id, "kind": "chat", "messages": msgs, "mode": "thinking"}

CODE_ASK = ["Explain what this file does and point out anything suspicious.", "Review this code for bugs, undefined "
            "behaviour and security problems.", "Refactor this to be cleaner and faster, keep the behaviour.",
            "Add error handling and tests for this.", "Port this to idiomatic Rust.", "Port this to modern C++20.",
            "Why does this fail to compile / crash at runtime? Walk through it.", "Document the public API of this "
            "module.", "Find the performance bottleneck here.", "Convert this to TypeScript with strict types."]
BOOST = {"C++": 3.0, "Rust": 4.0, "JavaScript": 2.5, "TypeScript": 3.0, "C": 2.0, "Assembly": 3.0, "Shell": 2.5,
         "Python": 1.5, "Makefile": 1.5, "CMake": 1.5, "Dockerfile": 1.5, "PowerShell": 1.5, "GO": 1.5}
FENCE_LANG = {"C++": "cpp", "C": "c", "Rust": "rust", "JavaScript": "javascript", "TypeScript": "typescript",
              "Shell": "bash", "Python": "python", "Assembly": "asm", "GO": "go", "C#": "csharp"}

def code_doc(lang, path, code, rng, src_id):
    if rng.random() < 0.5:
        return {"cat": "code", "id": src_id, "kind": "text", "text": code, "lang": lang}
    f = FENCE_LANG.get(lang, lang.lower().replace(" ", ""))
    u = f"{rng.choice(CODE_ASK)}\n\n`{path}`:\n```{f}\n{code}\n```" if rng.random() < 0.5 else \
        f"```{f}\n// {path}\n{code}\n```\n\n{rng.choice(CODE_ASK)}"
    msgs = [{"role": "user", "content": u}]
    if rng.random() < 0.3: msgs.insert(0, {"role": "system", "content": "You are an expert programmer."})
    return {"cat": "code", "id": src_id, "kind": "chat", "messages": msgs, "mode": rng.choice(["thinking", "chat"]),
            "lang": lang}

RE_ASK_ASM = ["Decompile this x86-64 function (AT&T syntax, from objdump of an optimized build) back into readable "
              "C/C++ source.", "What does this function do? Recover the original source.",
              "I'm reversing a stripped binary. Reconstruct the source of this routine:"]
RE_ASK_GHIDRA = ["Clean up this Ghidra decompiler output into readable C with real types and names.",
                 "Here is Ghidra pseudo-C from a crackme. Rewrite it as the original source and explain it.",
                 "Recover the original C function from this decompilation:"]

def objdump_docs(rng, n, seed_bins):
    """Intel-syntax disassembly of local binaries as tool output in an RE terminal session."""
    out = []
    bins = [b for b in seed_bins if os.path.isfile(b)]
    rng.shuffle(bins)
    for b in bins:
        if len(out) >= n: break
        try:
            d = subprocess.run(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", "-C", b], capture_output=True,
                               text=True, timeout=60).stdout
        except Exception:
            continue
        funcs = [m.start() for m in re.finditer(r"\n[0-9a-f]+ <[^>]+>:\n", d)]
        if len(funcs) < 8: continue
        for _ in range(3):
            s = rng.choice(funcs[:-1])
            chunk = "\n".join(d[s:].split("\n")[1:rng.randint(60, 220)])
            sysmsg, tools = HARNESS[2]
            name = os.path.basename(b)
            cid = f"call_od_{rng.randrange(1 << 30):x}"
            cmd = f"objdump -d -M intel --no-show-raw-insn -C {b} | less"
            msgs = [{"role": "system", "content": sysmsg, "tools": tools},
                    {"role": "user", "content": f"Reverse `{name}`: find the function that handles its input and tell "
                                                f"me what it does, any memory-safety issues included."},
                    {"role": "assistant", "reasoning_content": f"Start with the disassembly of {name}.", "content": "",
                     "tool_calls": [{"id": cid, "type": "function", "function": {
                         "name": "bash", "arguments": json.dumps({"command": cmd})}}]},
                    {"role": "tool", "tool_call_id": cid, "content": chunk}]
            out.append({"cat": "re", "id": f"objdump:{b}:{s}", "kind": "chat", "messages": msgs, "mode": "thinking"})
    return out

def pq_rows(path, cols, n, rng, filt=None):
    """n random rows of a parquet file (whole row groups sampled, then rows), only `cols` read."""
    p = pq.ParquetFile(path)
    rgs = list(range(p.num_row_groups)); rng.shuffle(rgs)
    out = []
    for g in rgs:
        t = p.read_row_group(g, columns=cols).to_pylist()
        rng.shuffle(t)
        out += [r for r in t if filt is None or filt(r)]
        if len(out) >= n: break
    return out[:n]

def jsonl_sample(path, n, rng, every=1):
    out = []
    with open(path, encoding="utf8") as f:
        for i, ln in enumerate(f):
            if i % every == 0 and ln.strip(): out.append(ln)
    rng.shuffle(out)
    return [json.loads(x) for x in out[:n]]

def collect(a, rng):
    R = a.raw
    docs = collections.defaultdict(list)
    # terminal
    T = f"{R}/nvidia__Nemotron-Terminal-Corpus/synthetic_tasks/skill_based"
    tfiles = sorted(glob.glob(f"{T}/*/*/data_filtered.parquet"))
    seen = set()
    for f in tfiles:
        for r in pq_rows(f, ["conversations", "trial_name", "task"], a.per_term, rng):
            if r["task"] in seen: continue                       # one episode per task: diversity
            seen.add(r["task"])
            d = terminus(r["conversations"], rng, "nemo:" + r["task"])
            if d: docs["terminal"].append(d)
    for r in pq_rows(f"{R}/open-thoughts__OpenThoughts-Agent-v1-SFT/data/train-00000-of-00001.parquet",
                     ["conversations", "task"], a.per_term, rng):
        if r["task"] in seen: continue
        seen.add(r["task"])
        d = terminus(r["conversations"], rng, "ota:" + r["task"])
        if d: docs["terminal"].append(d)
    # swe
    for r in pq_rows(f"{R}/SWE-bench__SWE-smith-trajectories/data/ticks-00000-of-00008.parquet",
                     ["messages", "traj_id", "instance_id"], 900, rng):
        docs["swe"].append(swe_smith(r["messages"], rng, "swesmith:" + r["instance_id"]))
    # code: all languages
    allc = []
    for f in sorted(glob.glob(f"{R}/codeparrot__github-code-clean/data/*.parquet")):
        t = pq.read_table(f, columns=["language", "size", "repo_name", "path"])
        allc += [(f, i, l, s, rp, pa_) for i, (l, s, rp, pa_) in enumerate(zip(
            t["language"].to_pylist(), t["size"].to_pylist(), t["repo_name"].to_pylist(), t["path"].to_pylist()))
            if 200 <= s <= 60000 and "node_modules" not in pa_ and ".min." not in pa_]
    bytes_l = collections.Counter()
    for x in allc: bytes_l[x[2]] += x[3]
    w = {l: math.sqrt(b) * BOOST.get(l, 1.0) for l, b in bytes_l.items()}
    W = sum(w.values())
    byl = collections.defaultdict(list)
    for x in allc: byl[x[2]].append(x)
    pick = []
    for l, xs in byl.items():
        rng.shuffle(xs)
        pick += xs[:max(4, int(a.code_docs * w[l] / W))]
    want = collections.defaultdict(set)
    for f, i, *_ in pick: want[f].add(i)
    for f, idx in want.items():
        t = pq.read_table(f, columns=["code"])["code"]
        for x in pick:
            if x[0] == f and x[1] in idx:
                docs["code"].append(code_doc(x[2], f"{x[4]}/{x[5]}", t[x[1]].as_py(), rng, f"cp:{x[4]}/{x[5]}"))
    rs = [p for p in sorted(glob.glob(os.path.expanduser("~/.cargo/registry/src/*/*/src/**/*.rs"), recursive=True))
          if 400 <= os.path.getsize(p) <= 60000]
    rng.shuffle(rs)
    for p in rs[:a.rust_local]:
        crate = p.split("/src/")[1] if p.count("/src/") > 1 else p
        docs["code"].append(code_doc("Rust", crate, open(p, encoding="utf8", errors="replace").read(), rng,
                                     "cargo:" + crate))
    print("code languages:", collections.Counter(d["lang"] for d in docs["code"]).most_common(), flush=True)
    # reasoning
    for r in pq_rows(f"{R}/open-r1__codeforces-cots/solutions/train-00000-of-00010.parquet",
                     ["id", "prompt", "generation", "finish_reason"], 700, rng,
                     filt=lambda r: r["finish_reason"] == "stop" and "</think>" in (r["generation"] or "")):
        g = r["generation"]
        th, ans = g.split("</think>", 1)
        docs["reasoning"].append({"cat": "reasoning", "id": "cf:" + r["id"], "kind": "chat", "mode": "thinking",
                                  "messages": [{"role": "user", "content": r["prompt"]},
                                               {"role": "assistant", "reasoning_content": th.replace("<think>", "").strip(),
                                                "content": ans.strip()}]})
    # re
    tb = pa.ipc.open_stream(open(f"{R}/LLM4Binary__decompile-bench/data-00000-of-00017.arrow", "rb")).read_all()
    idx = list(range(tb.num_rows)); rng.shuffle(idx)
    for i in idx[:a.re_docs]:
        r = tb.slice(i, 1).to_pylist()[0]
        if len(r["asm"]) > 24000: continue
        cpp = r["file"].endswith((".cpp", ".cc", ".cxx", ".hpp"))
        docs["re"].append({"cat": "re", "id": "dbench:" + r["file"] + ":" + r["name"], "kind": "chat",
                           "mode": rng.choice(["thinking", "chat"]), "messages": [
            {"role": "user", "content": f"{rng.choice(RE_ASK_ASM)}\n\n```asm\n{r['asm']}\n```"},
            {"role": "assistant", "reasoning_content": "", "content":
             f"```{'cpp' if cpp else 'c'}\n{r['code']}\n```"}]})
    for r in pq_rows(f"{R}/LLM4Binary__decompile-ghidra-100k/data/train-00000-of-00001.parquet",
                     ["instruction", "output"], a.re_docs // 2, rng):
        docs["re"].append({"cat": "re", "id": "ghidra:" + str(hid(r["instruction"])), "kind": "chat",
                           "mode": rng.choice(["thinking", "chat"]), "messages": [
            {"role": "user", "content": f"{rng.choice(RE_ASK_GHIDRA)}\n\n```c\n{r['instruction']}\n```"},
            {"role": "assistant", "reasoning_content": "", "content": f"```c\n{r['output']}\n```"}]})
    bins = sorted(glob.glob("/usr/bin/*"))
    docs["re"] += objdump_docs(rng, a.re_docs // 4, rng.sample(bins, min(400, len(bins))))
    # cyber
    for r in jsonl_sample(f"{R}/Trendyol__Trendyol-Cybersecurity-Instruction-Tuning-Dataset/CyberSec-Dataset_escaped.jsonl",
                          a.cyber_docs, rng):
        docs["cyber"].append({"cat": "cyber", "id": "trendyol:" + str(hid(r["user"])), "kind": "chat",
                              "mode": rng.choice(["thinking", "chat"]), "messages": [
            {"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]},
            {"role": "assistant", "reasoning_content": "", "content": r["assistant"]}]})
    for r in jsonl_sample(f"{R}/AlicanKiraz0__All-CVE-Records-Training-Dataset/all_cve_database.jsonl",
                          a.cyber_docs // 2, rng, every=7):
        docs["cyber"].append({"cat": "cyber", "id": "cve:" + str(hid(r["User"])), "kind": "chat",
                              "mode": rng.choice(["thinking", "chat"]), "messages": [
            {"role": "system", "content": r["System"]}, {"role": "user", "content": r["User"]},
            {"role": "assistant", "reasoning_content": "", "content": r["Assistant"]}]})
    for r in jsonl_sample(f"{R}/CyberNative__Code_Vulnerability_Security_DPO/secure_programming_dpo.json",
                          a.cyber_docs // 2, rng):
        bad = rng.random() < 0.5
        u = (f"Audit this {r['lang']} code and fix the vulnerability.\n\n{r['rejected']}" if bad
             else r["question"])
        ans = (f"{r['vulnerability']}\n\nFixed version:\n\n{r['chosen']}" if bad else r["chosen"])
        docs["cyber"].append({"cat": "cyber", "id": "cybernative:" + str(hid(r["question"])), "kind": "chat",
                              "mode": rng.choice(["thinking", "chat"]), "messages": [
            {"role": "user", "content": u}, {"role": "assistant", "reasoning_content": "", "content": ans}]})
    # general
    for r in pq_rows(f"{R}/HuggingFaceTB__smollm-corpus/cosmopedia-v2/train-00000-of-00104.parquet",
                     ["text", "prompt"], 600, rng):
        docs["general"].append({"cat": "general", "id": "cosmo:" + str(hid(r["text"][:200])), "kind": "text",
                                "text": r["text"]})
    return docs

# ---------------------------------------------------------------- render, tokenize, pack
def render(d, E, rng):
    if d["kind"] == "text":
        return None, d["text"]
    eff = rng.choice([50, 75, 75, 100])
    return E.encode_messages(d["messages"], thinking_mode=d["mode"], reasoning_effort=eff), None

def tokenize(d, E, tok, rng):
    prompt, text = render(d, E, rng)
    if prompt is not None:
        ids = tok.encode(prompt, add_special_tokens=False).ids                 # BOS is in the prompt
        assert ids[0] == BOS, d["id"]
        return ids
    return [BOS] + tok.encode(text, add_special_tokens=False).ids + [EOS]

def window(ids, cols, rng):
    if len(ids) <= cols: return ids
    if rng.random() < 0.2: return ids[:cols]                                  # the request start: system + tools
    s = rng.randrange(0, len(ids) - cols)
    return ids[s:s + cols]

def pack(seqs, cols, rng):
    """Short sequences back to back (whole), long ones one window each; every row exactly cols tokens."""
    rows, cur = [], []
    for ids in seqs:
        ids = window(ids, cols, rng)
        if len(ids) == cols: rows.append(ids); continue
        cur += ids
        if len(cur) >= cols:
            rows.append(cur[:cols]); cur = []
    return rows

def interleave(by_cat, quota):
    """Low-discrepancy category order: slot k goes to the category furthest behind its share (largest deficit)."""
    n = sum(quota.values()); cnt = collections.Counter(); out = []
    for k in range(1, n + 1):
        c = max(quota, key=lambda c: (quota[c] * k / n - cnt[c], quota[c]) if cnt[c] < quota[c] else (-1e9, 0))
        out.append((c, by_cat[c][cnt[c]])); cnt[c] += 1
    return out

def quotas(n):
    tot = sum(SHARE.values())
    q = {c: int(n * s / tot) for c, s in SHARE.items()}
    for c in sorted(SHARE, key=lambda c: -(n * SHARE[c] / tot - q[c]))[:n - sum(q.values())]: q[c] += 1
    return q

def save(rows, path):
    flat = torch.tensor([t for r in rows for t in r], dtype=torch.long)
    off = torch.tensor([0] + list(torch.cumsum(torch.tensor([len(r) for r in rows]), 0)), dtype=torch.long)
    save_file({"tokens": flat, "offsets": off}, path)
    print(path, len(rows), "rows", flat.numel(), "tokens", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--eval-rows", type=int, default=64)
    ap.add_argument("--subsets", default="32,256", help="extra stratified files: the first N rows of the order")
    ap.add_argument("--per-term", type=int, default=160, help="trajectories sampled per terminal source file")
    ap.add_argument("--code-docs", type=int, default=7000)
    ap.add_argument("--rust-local", type=int, default=500)
    ap.add_argument("--re-docs", type=int, default=2400)
    ap.add_argument("--cyber-docs", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    E = enc_mod(a.ckpt)
    tok = Tokenizer.from_file(os.path.join(a.ckpt, "tokenizer.json"))
    for s, i in (("<｜User｜>", 128803), ("<｜Assistant｜>", 128804), ("｜DSML｜", 128825)):
        assert tok.encode(s, add_special_tokens=False).ids == [i], s
    docs = collect(a, rng)
    qc, qe = quotas(a.rows), quotas(a.eval_rows)
    cal, ev, samples, stats = {}, {}, [], {}
    for c, ds in docs.items():
        rng.shuffle(ds)
        held = [d for d in ds if hid(d["id"]) % 16 == 0]
        train = [d for d in ds if hid(d["id"]) % 16 != 0]
        ntok = []
        for name, part, need, dst in (("cal", train, qc[c], cal), ("eval", held, qe[c], ev)):
            seqs, rows = [], []
            for d in part:
                seqs.append(tokenize(d, E, tok, rng)); ntok.append(len(seqs[-1]))
                if len(samples) < 400 and rng.random() < 0.02: samples.append({"cat": c, "id": d["id"],
                    "text": tok.decode(seqs[-1][:3000], skip_special_tokens=False)})
                if len(seqs) % 50 == 0:
                    rows = pack(seqs, a.cols, random.Random(a.seed + 1))
                    if len(rows) >= need: break
            rows = pack(seqs, a.cols, random.Random(a.seed + 1))
            assert len(rows) >= need, f"{c} {name}: {len(rows)} rows < {need} ({len(part)} docs): fetch more"
            dst[c] = rows[:need]
        stats[c] = {"docs": len(ds), "held_docs": len(held), "cal_rows": qc[c], "eval_rows": qe[c],
                    "median_doc_tokens": sorted(ntok)[len(ntok) // 2]}
        print(c, stats[c], flush=True)
    order = interleave(cal, qc)
    os.makedirs(a.out, exist_ok=True)
    save([r for _, r in order], f"{a.out}/cal_code_{a.rows}x{a.cols}.safetensors")
    for n in [int(x) for x in a.subsets.split(",") if x]:
        sub = interleave({c: cal[c] for c in cal}, quotas(n))
        save([r for _, r in sub], f"{a.out}/cal_code_{n}x{a.cols}.safetensors")
    save([r for _, r in interleave(ev, qe)], f"{a.out}/eval_code_{a.eval_rows}x{a.cols}.safetensors")
    import resource
    print("peak RSS", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MB", flush=True)
    json.dump({"share": SHARE, "rows_cal": [c for c, _ in order], "stats": stats, "args": vars(a)},
              open(f"{a.out}/manifest.json", "w"), indent=1)
    with open(f"{a.out}/samples.jsonl", "w") as f:
        for s in samples: f.write(json.dumps(s, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
