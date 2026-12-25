"""Check every Markdown link in the given files.

External links: fetched with curl (redirects followed); anything but 200 is reported.
Relative links: the target file must exist (anchors are not checked).
Usage: uv run python scripts/check_links.py FILE... [--allow-missing PREFIX ...]
"""
import pathlib
import re
import subprocess
import sys

KNOWN_BOT_BLOCKED = {"https://decisions.civilresolutionbc.ca/crt/crtd/en/525448/1/document.do"}

args = sys.argv[1:]
allow = []
if "--allow-missing" in args:
    i = args.index("--allow-missing")
    allow, args = args[i + 1:], args[:i]

bad, seen = 0, {}
for name in args:
    path = pathlib.Path(name)
    text = path.read_text()
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"(?<![(\[])(https?://[^\s)>\]`\"']+)", text)
    for link in dict.fromkeys(links):
        link = link.rstrip(".,;")
        if link.startswith("http"):
            if link in KNOWN_BOT_BLOCKED or re.match(r"https?://(localhost|127\.0\.0\.1)", link):
                continue
            if link not in seen:
                seen[link] = subprocess.run(["curl", "-sIL", "-A", "Mozilla/5.0", "--max-time", "25", "-o", "/dev/null", "-w", "%{http_code}", link],
                                            capture_output=True, text=True).stdout
            if seen[link] != "200":
                bad += 1
                print(f"{seen[link]}  {name}: {link}")
        elif not link.startswith(("#", "mailto:")):
            target = (path.parent / link.split("#")[0]).resolve()
            if not target.exists():
                rel = str(target.relative_to(pathlib.Path.cwd())) if target.is_relative_to(pathlib.Path.cwd()) else str(target)
                if any(rel.startswith(a) for a in allow):
                    continue
                bad += 1
                print(f"MISSING  {name}: {link}")
print(f"{len(seen)} external links checked, {bad} problems")
sys.exit(1 if bad else 0)
