#!/usr/bin/env python3
"""Tokenizer parity: C++ test_tok vs HF tokenizers on Odin texts + a unicode fuzz set. Usage: check_tok.py MODEL_DIR TEST_TOK texts.jsonl"""
import json, random, subprocess, sys, tempfile
from tokenizers import Tokenizer
d, exe, tf = sys.argv[1:4]
tk = Tokenizer.from_file(f"{d}/tokenizer.json"); tk.no_padding(); tk.enable_truncation(2048)
texts = [json.loads(l)["text"] for l in open(tf)]
texts += ["café naïve RÉSUMÉ Ångström", "İstanbul ß ΑΣ ΟΔΟΣ ﬁ ﬀ ½ ²", "한국어 텍스트 안녕하세요", "日本語のテキスト 中文 ㄅ 丽",
          "emoji 🚀🔥 👩‍👩‍👧 flags 🇦🇺", "tab\there\nnew\r\nline\x00nul\x7f​ zw﻿bom", "a" * 150 + " b",
          "combining é ä ́alone", "C++ std::vector<int> x->y; a_b-c.d/e", "   ", "", " nbsp　ideo",
          "Ⅻ ℃ ㎏ Ｆｕｌｌｗｉｄｔｈ！", "ǅ ǈ ẞ", "\U0001d400\U0001d41a math bold", "unaffable unbelievably antidisestablishmentarianism"]
random.seed(7)
pools = [(0x20, 0x7f), (0xa0, 0x24f), (0x370, 0x3ff), (0x400, 0x4ff), (0x590, 0x6ff), (0x900, 0x97f), (0xe00, 0xe7f),
         (0x1100, 0x11ff), (0x2000, 0x206f), (0x3000, 0x30ff), (0x4e00, 0x4f00), (0xac00, 0xd7a3), (0xf900, 0xfaff),
         (0xfe00, 0xffef), (0x1f300, 0x1f6ff), (0x10000, 0x10fff), (0x1d400, 0x1d7ff), (0x0, 0x20)]
for _ in range(3000):
    s = []
    for _ in range(random.randint(1, 40)):
        lo, hi = random.choice(pools); cp = random.randint(lo, hi)
        if 0xD800 <= cp <= 0xDFFF: continue
        s.append(chr(cp))
        if random.random() < 0.2: s.append(' ')
    texts.append(''.join(s))
with tempfile.NamedTemporaryFile('wb', delete=False) as f:
    for t in texts:
        b = t.encode('utf-8'); f.write(b"%d\n" % len(b) + b + b"\n")
out = subprocess.run([exe, f"{d}/vocab.txt", f.name], capture_output=True, text=True, check=True).stdout.splitlines()
bad = 0
for t, line in zip(texts, out):
    want = tk.encode(t).ids; got = [int(x) for x in line.split()]
    if want != got:
        bad += 1
        if bad <= 8: print("MISMATCH", repr(t[:80]), "\n  hf ", want[:30], "\n  cpp", got[:30])
print(f"{len(texts)} texts, {bad} mismatches")
