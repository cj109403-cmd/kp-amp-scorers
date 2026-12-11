"""Reading and validating the peptides to score: FASTA, TSV/CSV, limits."""

import pytest

from amp_classifier.inputs import LEN_MAX, LEN_MIN, MAX_ROWS, check_input, read_input

BOM = chr(0xFEFF)  # the byte order mark, written as code so that no invisible character sits in this file
IDS = [f"pep{k}" for k in range(6)]


@pytest.fixture
def seqs(peptides):
    return peptides(6, 15, 40, seed=104)


def read_and_check(path):
    ids, seqs = read_input(path)
    check_input(ids, seqs)
    return ids, seqs


def test_limits_are_the_validated_range():
    assert (LEN_MIN, LEN_MAX, MAX_ROWS) == (8, 50, 20_000)


# ---------------------------------------------------------------- FASTA


def test_fasta_wrapped_lines_are_joined_and_description_is_dropped(write_file, seqs):
    text = "".join(f">{i} some description\n{s[:7]}\n{s[7:15]}\n{s[15:]}\n" for i, s in zip(IDS, seqs, strict=True))
    assert read_input(write_file(text)) == (IDS, seqs)


def test_fasta_with_crlf_bom_and_blank_lines(write_file, seqs):
    text = BOM + "\r\n\r\n" + "".join(f">{i}\r\n{s[:9]}\r\n{s[9:]}\r\n\r\n" for i, s in zip(IDS, seqs, strict=True))
    assert read_input(write_file(text)) == (IDS, seqs)


def test_fasta_id_is_the_first_word_of_the_header(write_file):
    path = write_file(">first second\tthird\nACDEFGHIK\n")
    assert read_input(path) == (["first"], ["ACDEFGHIK"])


def test_fasta_sequence_lines_are_stripped(write_file):
    path = write_file(">a\n  ACDEF  \n\tGHIK\t\n")
    assert read_input(path) == (["a"], ["ACDEFGHIK"])


def test_fasta_keeps_the_case_and_check_input_rejects_lower_case(write_file):
    ids, seqs = read_input(write_file(">a\nacdefghik\n"))
    assert seqs == ["acdefghik"]
    with pytest.raises(ValueError, match="letters outside the 20 standard amino acids"):
        check_input(ids, seqs)


def test_fasta_header_without_a_name_gives_an_empty_id(write_file):
    ids, seqs = read_input(write_file(">\nACDEFGHIK\n"))
    assert ids == [""]
    with pytest.raises(ValueError, match="an id is empty"):
        check_input(ids, seqs)


def test_fasta_record_without_sequence_is_an_empty_sequence(write_file):
    ids, seqs = read_input(write_file(">a\nACDEFGHIK\n>b\n>c\nACDEFGHIK\n"))
    assert (ids, seqs) == (["a", "b", "c"], ["ACDEFGHIK", "", "ACDEFGHIK"])
    with pytest.raises(ValueError, match=r"\('b', 'empty sequence'\)"):
        check_input(ids, seqs)


# ---------------------------------------------------------------- tables


def table(delimiter, header, rows):
    return "\n".join(delimiter.join(row) for row in [header, *rows]) + "\n"


TABLE_CASES = {
    "tsv": lambda ids, seqs: table("\t", ["id", "sequence"], zip(ids, seqs, strict=True)),
    "csv": lambda ids, seqs: table(",", ["id", "sequence"], zip(ids, seqs, strict=True)),
    "row_id": lambda ids, seqs: table(",", ["row_id", "sequence"], zip(ids, seqs, strict=True)),
    "extra_columns_any_order": lambda ids, seqs: table(
        "\t", ["note", "sequence", "id", "label"], [("n", s, i, "x") for i, s in zip(ids, seqs, strict=True)]
    ),
    "id_wins_over_row_id": lambda ids, seqs: table(
        "\t", ["row_id", "id", "sequence"], [(f"r{i}", i, s) for i, s in zip(ids, seqs, strict=True)]
    ),
    "padded_cells_blank_lines_crlf": lambda ids, seqs: (
        "id\tsequence\r\n" + "".join(f" {i} \t {s} \r\n\r\n" for i, s in zip(ids, seqs, strict=True))
    ),
    "trailing_empty_cells": lambda ids, seqs: (
        "id\tsequence\t\n" + "".join(f"{i}\t{s}\t\t\n" for i, s in zip(ids, seqs, strict=True))
    ),
    "trailing_empty_header_cell_csv": lambda ids, seqs: (
        "id,sequence,\n" + "".join(f"{i},{s},\n" for i, s in zip(ids, seqs, strict=True))
    ),
    "quoted_csv": lambda ids, seqs: "id,sequence\n" + "".join(f'"{i}","{s}"\n' for i, s in zip(ids, seqs, strict=True)),
    "bom": lambda ids, seqs: BOM + table("\t", ["id", "sequence"], zip(ids, seqs, strict=True)),
}


@pytest.mark.parametrize("case", TABLE_CASES)
def test_table_variants_give_the_same_ids_and_sequences(case, write_file, seqs):
    path = write_file(TABLE_CASES[case](IDS, seqs))
    assert read_and_check(path) == (IDS, seqs)


def test_table_without_the_needed_columns_lists_what_it_found(write_file):
    with pytest.raises(ValueError, match=r"needs the columns id \(or row_id\) and sequence; found \['foo', 'bar'\]"):
        read_input(write_file("foo\tbar\n1\t2\n"))


@pytest.mark.parametrize("text", ["id\tseq\na\tACDEFGHIK\n", "sequence\nACDEFGHIK\n", "ID,Sequence\na,ACDEFGHIK\n"])
def test_column_names_are_exact(write_file, text):
    with pytest.raises(ValueError, match="needs the columns"):
        read_input(write_file(text))


@pytest.mark.parametrize("content", ["", "   ", BOM, "\n\n"])
def test_empty_file_is_refused(write_file, content):
    with pytest.raises(ValueError, match="empty input file"):
        read_input(write_file(content))


def test_missing_file_is_an_os_error(tmp_path):
    with pytest.raises(OSError):
        read_input(tmp_path / "does_not_exist.fasta")


def test_short_row_gives_an_empty_sequence_that_check_input_refuses(write_file):
    ids, seqs = read_input(write_file("id\tsequence\na\nb\tACDEFGHIK\n"))
    assert (ids, seqs) == (["a", "b"], ["", "ACDEFGHIK"])
    with pytest.raises(ValueError, match="empty sequence"):
        check_input(ids, seqs)


def test_whitespace_only_id_is_an_empty_id(write_file):
    ids, seqs = read_input(write_file("id\tsequence\n  \tACDEFGHIK\n"))
    with pytest.raises(ValueError, match="an id is empty"):
        check_input(ids, seqs)


# ---------------------------------------------------------------- duplicate header names, wide rows


@pytest.mark.parametrize(
    "text",
    [
        "id\tsequence\tsequence\na\tACDEFGHIK\tKLMNPQRST\n",
        "id,sequence,sequence\na,ACDEFGHIK,KLMNPQRST\n",
        "id\tid\tsequence\na\tb\tACDEFGHIK\n",
    ],
    ids=["tsv_sequence_twice", "csv_sequence_twice", "id_twice"],
)
def test_duplicate_header_names_are_refused(write_file, text):
    with pytest.raises(ValueError, match="duplicate column names"):
        read_input(write_file(text))


def test_several_empty_header_cells_are_not_duplicates(write_file):
    ids, seqs = read_input(write_file("id\tsequence\t\t\na\tACDEFGHIK\t\t\n"))
    assert (ids, seqs) == (["a"], ["ACDEFGHIK"])


@pytest.mark.parametrize(
    "text",
    ["id\tsequence\na\tACDEFGHIK\nb\tKLMNPQRST\tEXTRA\n", "id,sequence\na,ACDEFGHIK\nb,KLMNPQRST,EXTRA\n"],
    ids=["tsv", "csv"],
)
def test_data_row_wider_than_the_header_is_refused(write_file, text):
    with pytest.raises(ValueError, match=r"data row\(s\) \[2\] .* have more cells than the header"):
        read_input(write_file(text))


def test_extra_empty_cells_do_not_count_as_wide(write_file):
    ids, seqs = read_input(write_file("id\tsequence\na\tACDEFGHIK\t\nb\tKLMNPQRST\t\t\n"))
    assert (ids, seqs) == (["a", "b"], ["ACDEFGHIK", "KLMNPQRST"])


def test_wide_rows_are_reported_by_row_number(write_file):
    rows = "".join(f"r{k}\tACDEFGHIK\t{'x' if k in (3, 5) else ''}\n" for k in range(1, 7))
    with pytest.raises(ValueError, match=r"data row\(s\) \[3, 5\]"):
        read_input(write_file("id\tsequence\n" + rows))


# ---------------------------------------------------------------- ids that would break the output TSV


@pytest.mark.parametrize("bad_id", ["a\tb", "a\nb", "a\rb", "\tx"], ids=["tab", "lf", "cr", "leading_tab"])
def test_check_input_refuses_ids_with_tab_or_line_break(bad_id):
    with pytest.raises(ValueError, match="1 id.s. contain a tab or line break"):
        check_input(["ok1", bad_id], ["ACDEFGHIK", "KLMNPQRST"])


@pytest.mark.parametrize(
    ("text", "delimiter"),
    [
        ('id,sequence\n"a\tb",ACDEFGHIK\n', ","),
        ('id,sequence\n"a\nb",ACDEFGHIK\n', ","),
        ('id\tsequence\n"a\tb"\tACDEFGHIK\n', "\t"),
    ],
    ids=["csv_tab", "csv_newline", "tsv_tab"],
)
def test_quoted_ids_with_tab_or_newline_are_refused(write_file, text, delimiter):
    assert delimiter in text.splitlines()[0]
    with pytest.raises(ValueError, match="tab or line break"):
        read_and_check(write_file(text))


def test_control_character_message_counts_and_lists_the_first_ones():
    ids = [f"bad\t{k}" for k in range(12)]
    with pytest.raises(ValueError) as caught:
        check_input(ids, ["ACDEFGHIK"] * 12)
    message = str(caught.value)
    assert message.startswith("12 id(s) contain a tab or line break")
    assert "bad\\t9" in message
    assert "bad\\t10" not in message


# ---------------------------------------------------------------- check_input


def test_valid_rows_at_the_length_bounds_pass():
    check_input(["short", "long"], ["A" * LEN_MIN, "C" * LEN_MAX])


@pytest.mark.parametrize(
    ("ids", "seqs", "match"),
    [
        ([], [], "no rows"),
        ([""], ["ACDEFGHIK"], "an id is empty"),
        (["a", "a"], ["ACDEFGHIK", "KLMNPQRST"], "ids are not unique"),
        (["a"], [""], "empty sequence"),
        (["a"], ["A" * (LEN_MIN - 1)], r"length 7 outside 8\.\.50"),
        (["a"], ["A" * (LEN_MAX + 1)], r"length 51 outside 8\.\.50"),
        (["a"], ["acdefghik"], "letters outside the 20 standard amino acids"),
        (["a"], ["ACDEFGHIX"], "letters outside"),
        (["a"], ["ACDEFGHIB"], "letters outside"),
        (["a"], ["ACDEFGHIU"], "letters outside"),
        (["a"], ["ACDEFGHI*"], "letters outside"),
        (["a"], ["ACDEFGHI-"], "letters outside"),
        (["a"], ["ACDE FGHI"], "letters outside"),
        (["a"], ["ACDEFGH1K"], "letters outside"),
    ],
)
def test_check_input_refuses(ids, seqs, match):
    with pytest.raises(ValueError, match=match):
        check_input(ids, seqs)


def test_ids_are_case_sensitive():
    check_input(["a", "A"], ["ACDEFGHIK", "KLMNPQRST"])


def test_check_input_lists_at_most_ten_bad_sequences():
    ids = [f"bad{k:02d}" for k in range(12)]
    with pytest.raises(ValueError) as caught:
        check_input(ids, ["ACD"] * 12)
    message = str(caught.value)
    assert message.startswith("12 sequence(s) cannot be scored")
    assert "bad09" in message
    assert "bad10" not in message


def test_check_input_reports_each_kind_of_problem_on_its_own_row():
    with pytest.raises(ValueError) as caught:
        check_input(["empty", "lower", "short", "fine"], ["", "acdefghik", "ACD", "ACDEFGHIK"])
    message = str(caught.value)
    assert "('empty', 'empty sequence')" in message
    assert "('lower', 'letters outside" in message
    assert "('short', 'length 3 outside 8..50')" in message
    assert "fine" not in message


def test_ids_and_sequences_of_different_length_are_refused():
    with pytest.raises(ValueError):
        check_input(["a", "b"], ["ACDEFGHIK"])


def test_row_cap_is_20000():
    ids = [f"r{k}" for k in range(MAX_ROWS + 1)]
    seqs = ["ACDEFGHIK"] * (MAX_ROWS + 1)
    check_input(ids[:MAX_ROWS], seqs[:MAX_ROWS])
    with pytest.raises(ValueError, match="more than 20,000 rows"):
        check_input(ids, seqs)


# ---------------------------------------------------------------- extra cells and the wide-row message


def test_more_sequences_than_ids_are_refused_too():
    with pytest.raises(ValueError):
        check_input(["a"], ["ACDEFGHIK", "KLMNPQRST"])


@pytest.mark.parametrize(
    "text",
    [
        "id\tsequence\na\tACDEFGHIK\t \t\t \nb\tKLMNPQRST\t   \n",
        "id,sequence\na,ACDEFGHIK, , \nb,KLMNPQRST,   \n",
    ],
    ids=["tsv", "csv"],
)
def test_current_behaviour_extra_cells_with_only_white_space_do_not_count_as_wide(write_file, text):
    assert read_input(write_file(text)) == (["a", "b"], ["ACDEFGHIK", "KLMNPQRST"])


@pytest.mark.parametrize("n_wide", [3, 10, 11, 25])
def test_the_wide_row_message_lists_at_most_ten_row_numbers(write_file, n_wide):
    # two ordinary rows, then n_wide rows with a third cell: the wide rows are data rows 3, 4, 5, ...
    rows = "".join(f"r{k}\tACDEFGHIK\t{'x' if k > 2 else ''}\n" for k in range(1, n_wide + 3))
    listed = list(range(3, 3 + min(n_wide, 10)))
    with pytest.raises(ValueError) as caught:
        read_input(write_file("id\tsequence\n" + rows))
    assert str(caught.value) == (
        f"data row(s) {listed} (counted after the header) have more cells than the header "
        "(2 columns): the extra cells would be dropped"
    )
