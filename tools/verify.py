"""Check a chapter: every link returns 200, every quoted phrase (>= 20 chars) appears in one of its sources.

Usage: python -I verify.py CHAPTER.md [extra_url ...]
Quotes inside code blocks are skipped. Prints FAIL lines for a human to look at.
"""
import html
import re
import subprocess
import sys

path = sys.argv[1]
md = open(path).read()
prose = re.sub(r"(?s)```.*?```", " ", md)
urls = sorted(set(re.findall(r"<(https?://[^>]+)>", md)) | set(re.findall(r"\]\((https?://[^)]+)\)", md)) | set(sys.argv[2:]))


def norm(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("—", "-").replace("–", "-").replace(" ", " ")
    t = re.sub(r"\s+", " ", t)
    return re.sub(r" ([,.;:)])", r"\1", t)


corpus = ""
bad = 0
for u in urls:
    r = subprocess.run(["curl", "-sL", "-A", "Mozilla/5.0", "--max-time", "30", "-w", "\n%{http_code}", u],
                       capture_output=True, text=True, errors="ignore")
    body, _, code = r.stdout.rpartition("\n")
    if code != "200":
        bad += 1
        print(f"FAIL link {code} {u}")
    body = re.sub(r"(?s)<(script|style)[^>]*>.*?</\1>", " ", body)
    corpus += " " + norm(html.unescape(re.sub(r"<[^>]+>", " ", body)))

quotes = []
for line in prose.splitlines():
    for q in re.findall(r'"([^"]{20,})"', line):
        quotes.append(q)
for q in quotes:
    if norm(q) not in corpus:
        bad += 1
        print(f"FAIL quote: {q[:110]}")
print(f"{len(urls)} links, {len(quotes)} quotes, {bad} problems")
