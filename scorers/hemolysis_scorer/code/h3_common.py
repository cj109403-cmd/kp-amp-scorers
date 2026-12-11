"""Shared helpers: input reading and validation, ranks, hashing. Standard library + numpy only."""
import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

STD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 6, 40          # accepted range (HemoPI2's range); the ESM-C head was trained on 10-20 aa
TRAIN_MIN, TRAIN_MAX = 10, 20     # training length range of the ESM-C head
DEFAULT_BATCH_SIZE = 16           # peptides per ESM-C forward pass (--batch-size)
DEFAULT_FP_THRESHOLD = 0.9999     # minimum cosine of the 3 probe embeddings to the stored reference vectors (--fingerprint-threshold)
CTERM = {"amide": "amide", "amidated": "amide", "nh2": "amide", "free": "free", "acid": "free", "cooh": "free",
         "": "unknown", "unknown": "unknown", "na": "unknown", "?": "unknown"}
CTERM_COLUMNS = {"c_term", "cterm", "c-term", "c term", "c_terminus", "cterminus"}


def safe_stdout():
    """Never die on a console that cannot encode a character (paths with non-ASCII names)."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="backslashreplace")
        except Exception:  # noqa: BLE001
            pass


def sha256_file(path, chunk=1 << 22):
    """SHA-256 (hex) of a file, read in chunks of 4 MiB so that the 2.3 GB model file is never held in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_pinned_files(root, pins, prefix="", sizes=None, size_only=()):
    """Compares the files under the folder root with pins = {relative path: SHA-256}; returns the list of problems ("missing: <prefix><path>", "hash differs: <prefix><path>").
    For the names in size_only the size recorded in sizes[name] is compared instead of the hash (used to skip the 2.3 GB hash)."""
    bad = []
    for name, sha in pins.items():
        p = root / name
        if not p.is_file():
            bad.append(f"missing: {prefix}{name}")
        elif name in size_only:
            size = p.stat().st_size
            if size != sizes[name]:
                bad.append(f"size differs: {prefix}{name} ({size} bytes, expected {sizes[name]})")
        elif sha256_file(p) != sha:
            bad.append(f"hash differs: {prefix}{name}")
    return bad


def _bad_id(ident):
    """True if the id has a control character (C0, DEL or C1) or a double quote."""
    return any(ord(c) < 32 or 127 <= ord(c) < 160 or c == '"' for c in ident)


def _seq(raw, ident):
    """Strip the ends; require ASCII, no internal whitespace, UPPERCASE letters (lowercase is often used for D-amino acids and is not accepted)."""
    s = str(raw).strip()
    if any(c.isspace() for c in s):
        raise ValueError(f"id '{ident}': the sequence contains spaces or other whitespace (two peptides in one cell?)")
    if not s.isascii():
        raise ValueError(f"id '{ident}': the sequence contains non-ASCII characters")
    if s != s.upper():
        raise ValueError(f"id '{ident}': lowercase letters are not accepted (they are often used for D-amino acids; the scores are for L-amino-acid peptides); write the sequence in uppercase if it is an L-peptide")
    return s


def _cell(x):
    """Text of a table cell: None -> empty, surrounding blanks and double quotes removed."""
    return str(x if x is not None else "").strip().strip('"').strip()


def _is_fasta(lines):
    """FASTA if the first line that is not a ';' comment starts with '>'."""
    first = next((ln for ln in lines if not ln.lstrip().startswith(";")), "")
    return first.lstrip().startswith(">")


def _parse_fasta(lines):
    """Raw records (dicts id, raw, c_term) of a FASTA text. ';' comment lines are skipped, a sequence may be wrapped over several lines; FASTA has no C-terminus column, so c_term is always 'unknown'."""
    rows = []
    cur = None
    for ln in lines:
        ln = ln.strip()
        if ln.startswith(";"):
            continue
        if ln.startswith(">"):
            tok = ln[1:].split()
            cur = {"id": tok[0] if tok else "", "raw": "", "c_term": "unknown"}
            rows.append(cur)
        elif cur is not None:
            if any(c.isspace() for c in ln):
                raise ValueError(f"id '{cur['id']}': the sequence contains spaces or other whitespace")
            cur["raw"] += ln
        else:
            raise ValueError("FASTA input: sequence text before the first '>' header")
    return rows


def _parse_table(lines):
    """Raw records (dicts id, raw, c_term) of a TSV/CSV text with a header line; c_term is already mapped to amide / free / unknown. Unused columns are named on stderr."""
    rows = []
    delim = "\t" if "\t" in lines[0] else ","
    table = []
    try:
        rd = csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
        for rec in rd:
            table.append(rec)
            if rd.line_num != len(table):  # one record per line, unless a quoted field runs over a line break: an unclosed quote would swallow the following rows without any error
                raise ValueError(f"table row {len(table)}: a quoted field runs over several lines (an unclosed double quote in a cell?); the rows after it cannot be read safely")
    except csv.Error as e:
        raise ValueError(f"the table could not be read ({e}); a field may be longer than 131072 characters")
    header = [_cell(h).lower() for h in table[0]]
    if len(set(header)) != len(header):
        raise ValueError("the header has duplicate column names")
    if "id" not in header or "sequence" not in header:
        raise ValueError("table input needs a header line with the columns 'id' and 'sequence' (optional: 'c_term'); tab- or comma-separated; for FASTA the first line must start with '>'")
    ci = [i for i, h in enumerate(header) if h in CTERM_COLUMNS]
    if len(ci) > 1:
        raise ValueError("the header has more than one C-terminus column")
    i_id, i_seq, i_ct = header.index("id"), header.index("sequence"), (ci[0] if ci else None)
    unused = [h for i, h in enumerate(header) if i not in (i_id, i_seq, i_ct)]
    if unused:
        print(f"note: columns not used: {', '.join(unused)}", file=sys.stderr)
    for k, r in enumerate(table[1:], start=2):
        if len(r) > len(header):
            raise ValueError(f"table row {k} has more cells than the header ({len(r)} > {len(header)})")
        if len(r) < len(header):
            raise ValueError(f"table row {k} has fewer cells than the header ({len(r)} < {len(header)})")
        ident = _cell(r[i_id])
        if not _cell(r[i_seq]):
            raise ValueError(f"id '{ident}' (table row {k}): the sequence cell is empty or missing")
        ct = CTERM.get(_cell(r[i_ct]).lower() if i_ct is not None else "")
        if ct is None:
            raise ValueError(f"id '{ident}': c_term must be amide, free, unknown or blank")
        rows.append({"id": ident, "raw": _cell(r[i_seq]), "c_term": ct})
    return rows


def _check_rows(rows):
    """Validates the raw records in file order (ids, then sequence, residues, length) and returns the final list of dicts id, sequence, c_term."""
    seen = set()
    out = []
    for r in rows:
        ident = r["id"]
        if not ident:
            raise ValueError("empty id")
        if _bad_id(ident):
            raise ValueError(f"id '{ident!r}' contains a control character or a quote")
        if ident in seen:
            raise ValueError(f"duplicate id: {ident}")
        seen.add(ident)
        s = _seq(r["raw"], ident)
        bad = sorted(set(s) - STD)
        if bad:
            raise ValueError(f"id '{ident}': residues outside the 20 standard amino acids: {''.join(bad)}")
        if not (MIN_LEN <= len(s) <= MAX_LEN):
            raise ValueError(f"id '{ident}': length {len(s)} outside {MIN_LEN}-{MAX_LEN} aa")
        out.append({"id": ident, "sequence": s, "c_term": r["c_term"]})
    return out


def read_input(path):
    """FASTA or TSV/CSV (columns id, sequence; optional c_term = amide / free / unknown). Returns a list of dicts id, sequence, c_term.
    CSV/TSV fields may be quoted (a quoted field may contain the delimiter but NOT a line break: a cell that starts with a double quote must be closed on the same line); a FASTA may start with ';' comment lines.
    Raises ValueError (one-line message) on: not UTF-8, empty file or table without peptides, duplicate/empty ids, ids with control characters or quotes, rows with a different number of cells than the header,
    a quoted field that runs over several lines (an unclosed quote),
    non-ASCII / lowercase / whitespace inside a sequence, residues outside the 20 standard amino acids, length outside 6-40, unknown c_term value. Columns that are not used are named on stderr."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the input file must be UTF-8 text (re-save it as UTF-8)")
    lines = [ln for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    if not lines:
        raise ValueError("the input file is empty")
    rows = _parse_fasta(lines) if _is_fasta(lines) else _parse_table(lines)
    if not rows:
        raise ValueError("the input has no peptides (header only?)")
    return _check_rows(rows)


def length_note(n):
    """Note for the output table: empty inside the 10-20 aa training range of the ESM-C head, otherwise a one-line warning (the score is still given)."""
    return "" if TRAIN_MIN <= n <= TRAIN_MAX else f"length {n} outside the {TRAIN_MIN}-{TRAIN_MAX} aa training range of the ESM-C head"


def avg_rank(x):
    """1-based ranks, ties get the average rank."""
    x = np.asarray(x, float)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def rank_pct(x):
    """average rank / n: smallest possible value 1/n (lowest risk in this batch), 1 = highest. Depends on the batch it is computed in."""
    return avg_rank(x) / len(x)
