"""The shipped example: its files agree with each other (no GPU), and the real run reproduces it (GPU only).

The GPU test needs a CUDA device, the ESM-C 600M folder and the model folder:
    AMP_ESMC_DIR=<ESM-C snapshot>  AMP_MODEL_DIR=<model folder next to SHA256SUMS.txt>  pytest -m gpu
"""

import csv
import json
import os
from pathlib import Path

import pytest

from amp_classifier import cli
from amp_classifier.inputs import check_input, read_input

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
INPUT = EXAMPLES / "example_input.fasta"
EXPECTED = EXAMPLES / "example_expected_output.tsv"


def read_expected():
    with open(EXPECTED, encoding="utf-8", newline="") as f:
        return list(csv.reader(f, delimiter="\t"))


def test_the_example_input_is_a_valid_input():
    ids, seqs = read_input(INPUT)
    check_input(ids, seqs)
    assert len(ids) == 12


def test_the_expected_output_has_the_ids_of_the_example_input_in_the_same_order():
    ids, _ = read_input(INPUT)
    rows = read_expected()
    assert [row[0] for row in rows[1:]] == ids
    assert len(ids) == 12


def test_the_expected_output_has_the_sequences_and_lengths_of_the_example_input():
    _, seqs = read_input(INPUT)
    rows = read_expected()[1:]
    assert [row[1] for row in rows] == seqs
    assert [row[2] for row in rows] == [str(len(s)) for s in seqs]


def test_the_expected_output_has_the_columns_and_notes_that_a_run_writes():
    header, *rows = read_expected()
    assert header == list(cli.OUT_COLUMNS)
    assert {len(row) for row in rows} == {len(header)}
    for row in rows:
        assert row[6] == (cli.NOTE_OK if int(row[2]) <= cli.LEN_PAM_MAX else cli.NOTE_LONG)


def test_the_expected_scores_are_written_as_lossless_floats():
    for row in read_expected()[1:]:
        for field in row[3:6]:
            assert repr(float(field)) == field


def test_the_expected_output_file_is_plain_utf8_with_unix_line_ends():
    raw = EXPECTED.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw
    assert raw.endswith(b"\n")


def _skip_unless_gpu_run_is_possible():
    esmc_dir, model_dir = os.environ.get("AMP_ESMC_DIR"), os.environ.get("AMP_MODEL_DIR")
    if not (esmc_dir and model_dir):
        pytest.skip("set AMP_ESMC_DIR and AMP_MODEL_DIR to run the GPU test")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return esmc_dir, model_dir


@pytest.mark.gpu
def test_the_example_is_reproduced_on_the_gpu(tmp_path, capsys):
    esmc_dir, model_dir = _skip_unless_gpu_run_is_possible()
    out = tmp_path / "example_output.tsv"
    argv = ["--input", str(INPUT), "--out", str(out), "--model-dir", model_dir, "--esmc-dir", esmc_dir]
    try:
        cli.main([*argv, "--compare", str(EXPECTED), "--tol", "0.05"])
    except SystemExit as stop:
        pytest.fail(f"score-e1 exited with status {stop.code}:\n{capsys.readouterr().out}")
    printed = capsys.readouterr().out
    assert "COMPARE OK (max difference <= 0.05)" in printed
    assert "COMPARE FAILED" not in printed
    with open(out, encoding="utf-8", newline="") as f:
        written_ids = [row[0] for row in csv.reader(f, delimiter="\t")][1:]
    assert written_ids == read_input(INPUT)[0]
    meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
    assert meta["n"] == 12
    assert meta["gpu"]
