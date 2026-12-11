#!/usr/bin/env python3
"""scan_pack.py -- look for e-mail addresses, local paths and credentials in a folder of text files.

PURPOSE   Used to clean this pack before upload; kept here so the same scan can be re-run.
USAGE     python3 -I -B tools/scan_pack.py <folder> [--lines] [--md out.md] [--extra patterns.json]
INPUT     every file under <folder>; binary files (containing a NUL byte) are skipped and counted.
          --extra: a JSON list of [category, name, regex, ignore_case(0/1), text_only(0/1)] to add your own terms
          (names, machine names, project-internal markers).  The pack's own scan used such a list; it is not shipped.
OUTPUT    a table "pattern | files hit | total hits" on stdout (and in the markdown file given with --md);
          with --lines also every hit as  path:line: snippet  (snippet cut to 140 characters).
NOTES     Standard library only.  Patterns marked text_only are applied to code/text files only (.py .sh .R .md .txt .json),
          because peptide sequences in data tables can look like key strings.
"""
import os, re, sys, json

PATTERNS = [
    # (category, name, regex, flags, text_only)
    ("personal", "email address", r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}(?![\w(\[])", 0, False),
    ("personal", "claude.ai session link / id", r"claude\.ai/code|session_0[0-9A-Za-z]{10,}", 0, False),
    ("path", "Windows drive path", r"(?<![A-Za-z])[A-Za-z]:[\\/]", 0, False),
    ("path", "WSL drive path /mnt/<letter>/", r"/mnt/[a-z]/", 0, False),
    ("path", "/home/<user>", r"/home/[A-Za-z0-9_.-]+", 0, False),
    ("path", "/Users/<user>", r"/Users/[A-Za-z0-9_.-]+", 0, False),
    ("secret", "password / passphrase words", r"password|passwd|passphrase", re.I, False),
    ("secret", "token / api key / secret words", r"\btokens?\b|api[_-]?key|\bsecrets?\b|credential", re.I, False),
    ("secret", "known key formats", r"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*KEY|Authorization:", 0, True),
]
TEXT_EXT = {".py", ".sh", ".r", ".md", ".txt", ".json", ".note", ".sha256"}


def load_patterns(argv):
    patterns = list(PATTERNS)
    if "--extra" in argv:
        for c, n, rx, ic, t in json.load(open(argv[argv.index("--extra") + 1], encoding="utf-8")):
            patterns.append((c, n, rx, re.I if ic else 0, bool(t)))
    return patterns


def scan(root, patterns):
    """Returns (hit counts {pattern name: {file: n}}, detail rows, number of files, number of binary files)."""
    compiled = [(n, re.compile(rx, fl), t) for _, n, rx, fl, t in patterns]
    hits = {n: {} for _, n, _, _, _ in patterns}
    detail, n_files, n_bin = [], 0, 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fname in sorted(filenames):
            path = os.path.join(dirpath, fname)
            rel = os.path.relpath(path, root)
            n_files += 1
            raw = open(path, "rb").read()
            if b"\0" in raw:
                n_bin += 1
                continue
            text = raw.decode("utf-8", "replace")
            is_text = os.path.splitext(fname)[1].lower() in TEXT_EXT
            for name, rx, text_only in compiled:
                if text_only and not is_text:
                    continue
                for _ in rx.finditer(rel):                       # the file name itself
                    hits[name][rel] = hits[name].get(rel, 0) + 1
                    detail.append((name, rel, 0, "(file name) " + rel))
                for i, line in enumerate(text.split("\n"), 1):
                    k = len(rx.findall(line))
                    if k:
                        hits[name][rel] = hits[name].get(rel, 0) + k
                        detail.append((name, rel, i, line.strip()[:140]))
    return hits, detail, n_files, n_bin


def main():
    argv = sys.argv[1:]
    if not argv:
        print(__doc__)
        sys.exit(2)
    root = argv[0]
    patterns = load_patterns(argv)
    hits, detail, n_files, n_bin = scan(root, patterns)
    out = [f"scanned {n_files} files ({n_bin} binary skipped) under {os.path.basename(os.path.abspath(root))}", "",
           "| category | pattern | files hit | total hits |", "|---|---|---|---|"]
    for cat, name, _, _, _ in patterns:
        out.append(f"| {cat} | {name} | {len(hits[name])} | {sum(hits[name].values())} |")
    if "--lines" in argv:
        out += ["", "hits:"] + [f"[{n}] {rel}:{i}: {s}" for n, rel, i, s in detail]
    report = "\n".join(out)
    print(report)
    if "--md" in argv:
        open(argv[argv.index("--md") + 1], "w", encoding="utf-8").write(report + "\n")


if __name__ == "__main__":
    main()
