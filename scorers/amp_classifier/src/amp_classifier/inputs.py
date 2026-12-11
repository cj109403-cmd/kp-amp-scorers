"""Reading and validating the peptides to score."""

import csv
import io
from pathlib import Path

from amp_classifier.alphabet import AA_SET

LEN_MIN, LEN_MAX = 8, 50  # the range the classifier was validated on
MAX_ROWS = 20_000


def read_input(path: str | Path) -> tuple[list[str], list[str]]:
    """Read ids and sequences from a FASTA file or a TSV/CSV table.

    FASTA: ">id" lines, wrapped sequence lines are joined. Table: columns ``id`` (or ``row_id``)
    and ``sequence``. Returns two lists in file order, stripped of white space. Whether the
    sequences are usable is decided by `check_input`.

    Raises:
        ValueError: for an empty file or a table without the required columns.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError("empty input file")
    return _read_fasta(text) if text.lstrip().startswith(">") else _read_table(text)


def _read_fasta(text: str) -> tuple[list[str], list[str]]:
    ids, seqs = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            fields = line[1:].split()
            ids.append(fields[0] if fields else "")
            seqs.append("")
        else:
            seqs[-1] += line
    return ids, seqs


def _read_table(text: str) -> tuple[list[str], list[str]]:
    delimiter = "\t" if "\t" in text.splitlines()[0] else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    rows = list(reader)
    columns = list(reader.fieldnames or [])
    named = [c for c in columns if c]
    if len(set(named)) != len(named):
        # DictReader would silently keep the last of two equal column names
        raise ValueError(f"the header has duplicate column names: {columns}")
    id_column = "id" if "id" in columns else ("row_id" if "row_id" in columns else None)
    if id_column is None or "sequence" not in columns:
        raise ValueError(f"a table input needs the columns id (or row_id) and sequence; found {columns}")
    # DictReader collects the cells of a row that is wider than the header under the key None
    wide = [k for k, row in enumerate(rows, 1) if any((x or "").strip() for x in row.get(None) or [])]
    if wide:
        raise ValueError(
            f"data row(s) {wide[:10]} (counted after the header) have more cells than the header "
            f"({len(columns)} columns): the extra cells would be dropped"
        )
    return [(r[id_column] or "").strip() for r in rows], [(r["sequence"] or "").strip() for r in rows]


def check_input(ids: list[str], seqs: list[str]) -> None:
    """Raise ValueError unless every (id, sequence) pair can be scored.

    Requires 1..MAX_ROWS rows, non-empty unique ids without tab or line break, and sequences of
    LEN_MIN..LEN_MAX upper-case standard amino acids.
    """
    if not ids:
        raise ValueError("no rows")
    if len(ids) > MAX_ROWS:
        raise ValueError(f"more than {MAX_ROWS:,} rows")
    if any(not i for i in ids):
        raise ValueError("an id is empty")
    with_control_char = [i for i in ids if any(c in i for c in "\t\r\n")]
    if with_control_char:
        raise ValueError(
            f"{len(with_control_char)} id(s) contain a tab or line break "
            f"(they would break the 7-column output TSV); first ones: {with_control_char[:10]}"
        )
    if len(set(ids)) != len(ids):
        raise ValueError("ids are not unique")
    bad = []
    for i, s in zip(ids, seqs, strict=True):
        if not s:
            bad.append((i, "empty sequence"))
        elif not set(s) <= AA_SET:
            bad.append((i, "letters outside the 20 standard amino acids (upper case only)"))
        elif not LEN_MIN <= len(s) <= LEN_MAX:
            bad.append((i, f"length {len(s)} outside {LEN_MIN}..{LEN_MAX}"))
    if bad:
        raise ValueError(f"{len(bad)} sequence(s) cannot be scored; first ones: {bad[:10]}")
