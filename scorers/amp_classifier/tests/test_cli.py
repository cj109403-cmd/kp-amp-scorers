"""The command line: helpers, every failure that happens before the GPU, and the whole run with a fake GPU stage."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import amp_classifier
from amp_classifier import cli
from amp_classifier.integrity import ESMC_WEIGHTS_SHA256, MANIFEST_NAME

SRC = Path(__file__).resolve().parents[1] / "src"
REAL_REQUIRE_GPU = cli.require_gpu
REAL_SCORE_ON_GPU = cli.score_on_gpu
LONG_NOTE = "length > 25: outside the 8-25 aa range on which the metric was evaluated"
OUT_COLUMNS = ["id", "sequence", "length", "E1", "LoRA_snapshot", "BMF", "note"]
META_KEYS = [
    "n",
    "order",
    "batch",
    "seconds",
    "input_sha256",
    "esmc_dir",
    "model_dir",
    "gpu",
    "python",
    "versions",
    "note",
]
RECORDED = ["torch", "esm", "transformers", "peft", "numpy", "biopython", "safetensors"]
# the nine model files that main() loads, spelled out by name
NINE = [
    "bmf/bmf_v1.npz",
    "reference_stats.json",
    "LORA_CONFIG.json",
    "lora/lora_s101_e3.pt",
    "lora/lora_s101_e4.pt",
    "lora/lora_s101_e5.pt",
    "lora/lora_s102_e3.pt",
    "lora/lora_s102_e4.pt",
    "lora/lora_s102_e5.pt",
]


# ---------------------------------------------------------------- fixtures and helpers


@pytest.fixture(autouse=True)
def _gpu_stage_is_off_unless_a_test_fakes_it(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("this test must not reach the GPU stage")

    monkeypatch.setattr(cli, "require_gpu", refuse)
    monkeypatch.setattr(cli, "score_on_gpu", refuse)


@pytest.fixture
def job(tmp_path, make_pack, esmc_dir, peptides):
    """A complete, fictional run: input FASTA (the last peptide is longer than 25), pack, ESM-C folder."""
    seqs = [*peptides(5, 9, 25, seed=1), *peptides(1, 30, 40, seed=2)]
    ids = [f"pep{k}" for k in range(len(seqs))]
    input_path = tmp_path / "input.fasta"
    records = "".join(f">{i} fictional\n{s[:10]}\n{s[10:]}\n" for i, s in zip(ids, seqs, strict=True))
    input_path.write_text(records, encoding="utf-8")
    pack = make_pack(tmp_path / "pack", loadable=True)
    out = tmp_path / "result.tsv"
    argv = ["--input", str(input_path), "--out", str(out), "--model-dir", str(pack / "model")]
    argv += ["--esmc-dir", str(esmc_dir)]
    return types.SimpleNamespace(
        ids=ids,
        seqs=seqs,
        input=input_path,
        pack=pack,
        model_dir=pack / "model",
        esmc_dir=esmc_dir,
        out=out,
        meta=Path(str(out) + ".meta.json"),
        argv=argv,
    )


@pytest.fixture
def weights_match(monkeypatch, esmc_dir):
    """Make the fake model.safetensors count as the ESM-C file E1 was trained with."""
    digest = hashlib.sha256((esmc_dir / "model.safetensors").read_bytes()).hexdigest()
    monkeypatch.setattr(cli, "ESMC_WEIGHTS_SHA256", digest)
    return digest


def fake_scores(n):
    k = np.arange(1, n + 1, dtype=np.float64)
    lora, bmf = k / 3.0, -k / 7.0
    return (lora + bmf) / 2, lora, bmf


@pytest.fixture
def gpu(monkeypatch, weights_match):
    """Deterministic stand-ins for require_gpu and score_on_gpu; ``gpu.calls`` records the scoring calls."""
    record = types.SimpleNamespace(calls=[], device="Fake GPU 1")

    def require_gpu():
        print("GPU Fake GPU 1, 20.0 of 24.0 GiB free; torch 0.0")
        return record.device

    def score_on_gpu(seqs, esmc_dir, model_dir, lora_config, bmf_params, ruler, order, batch):
        call = types.SimpleNamespace(
            seqs=list(seqs),
            esmc_dir=esmc_dir,
            model_dir=model_dir,
            lora_config=lora_config,
            bmf_keys=sorted(bmf_params),
            ruler=ruler,
            order=order,
            batch=batch,
        )
        record.calls.append(call)
        return fake_scores(len(seqs))

    monkeypatch.setattr(cli, "require_gpu", require_gpu)
    monkeypatch.setattr(cli, "score_on_gpu", score_on_gpu)
    return record


@pytest.fixture
def hashed(monkeypatch):
    """Paths that main() hashes, in order."""
    paths = []
    real = cli.sha256_file

    def recording(path, *args, **kwargs):
        paths.append(Path(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(cli, "sha256_file", recording)
    return paths


def exits(argv, capsys, code=2):
    """Run main(argv), expect SystemExit(code), return what was printed."""
    with pytest.raises(SystemExit) as caught:
        cli.main(argv)
    assert caught.value.code == code
    return capsys.readouterr().out


def with_option(argv, flag, value):
    argv = list(argv)
    argv[argv.index(flag) + 1] = str(value)
    return argv


def nothing_written(job):
    assert not job.out.exists()
    assert not job.meta.exists()


def read_table(path):
    text = path.read_bytes().decode("utf-8")
    assert text.endswith("\n")
    assert "\r" not in text
    return [line.split("\t") for line in text.splitlines()]


def manifest_error(argv, capsys, match):
    """main() ends a failed check of the model folder with one line "model check failed: ..." and exit status 2."""
    out = exits(argv, capsys)
    assert out.startswith("model check failed: ")
    assert out.count("\n") == 1
    assert re.search(match, out)


def subprocess_env():
    """Environment for a child process that imports the package from src/ and leaves no bytecode behind."""
    return {**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}


def run_module(argv, cwd):
    return subprocess.run(
        [sys.executable, "-B", "-m", "amp_classifier", *argv],
        cwd=cwd,
        env=subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def install_fake_torch(monkeypatch, available=True, free_gib=20.0, total_gib=24.0):
    cuda = types.SimpleNamespace(
        is_available=lambda: available,
        mem_get_info=lambda: (int(free_gib * 2**30), int(total_gib * 2**30)),
        get_device_name=lambda index: "Fake GPU 9000",
    )
    module = types.ModuleType("torch")
    module.cuda = cuda
    module.__version__ = "9.9.9"
    monkeypatch.setitem(sys.modules, "torch", module)


# ---------------------------------------------------------------- parser, fail, small helpers


def test_parser_defaults_and_flags():
    base = ["--input", "i", "--out", "o", "--model-dir", "m", "--esmc-dir", "e"]
    args = cli.build_parser().parse_args(base)
    assert (args.input, args.out, args.model_dir, args.esmc_dir) == ("i", "o", "m", "e")
    assert (args.order, args.batch, args.skip_esmc_hash, args.compare, args.tol) == ("sorted", 32, False, None, 0.05)
    more = ["--order", "given", "--batch", "5", "--skip-esmc-hash", "--compare", "x.tsv", "--tol", "0.5"]
    args = cli.build_parser().parse_args(base + more)
    assert (args.order, args.batch, args.skip_esmc_hash, args.compare, args.tol) == ("given", 5, True, "x.tsv", 0.5)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--input", "i"],
        ["--input", "i", "--out", "o", "--model-dir", "m", "--esmc-dir", "e", "--order", "random"],
        ["--input", "i", "--out", "o", "--model-dir", "m", "--esmc-dir", "e", "--batch", "many"],
        ["--input", "i", "--out", "o", "--model-dir", "m", "--esmc-dir", "e", "--batch", "0"],
        ["--input", "i", "--out", "o", "--model-dir", "m", "--esmc-dir", "e", "--batch", "-1"],
    ],
    ids=["nothing", "only_input", "bad_order", "batch_not_a_number", "batch_zero", "batch_negative"],
)
def test_parser_refuses_missing_flags_and_bad_values(argv, capsys):
    with pytest.raises(SystemExit) as caught:
        cli.build_parser().parse_args(argv)
    assert caught.value.code == 2
    assert "usage: score-e1" in capsys.readouterr().err


@pytest.mark.parametrize(("code", "args"), [(2, ()), (3, (3,))])
def test_fail_prints_the_message_and_exits_with_the_code(capsys, code, args):
    with pytest.raises(SystemExit) as caught:
        cli.fail("boom", *args)
    assert caught.value.code == code
    assert capsys.readouterr().out == "boom\n"


def test_write_scores_format_is_exact(tmp_path):
    ids, seqs = ["p1", "p2"], ["ACDEFGHIK", "ACDEFGHIKLMNPQRSTVWYACDEFG"]
    e1, lora, bmf = np.array([0.1, -2.5e-17]), np.array([1 / 3, 2.0]), np.array([-0.0, 1e22])
    path = tmp_path / "out.tsv"
    cli.write_scores(path, ids, seqs, e1, lora, bmf)
    expected = (
        "id\tsequence\tlength\tE1\tLoRA_snapshot\tBMF\tnote\n"
        "p1\tACDEFGHIK\t9\t0.1\t0.3333333333333333\t-0.0\tok\n"
        f"p2\tACDEFGHIKLMNPQRSTVWYACDEFG\t26\t-2.5e-17\t2.0\t1e+22\t{LONG_NOTE}\n"
    )
    assert path.read_bytes() == expected.encode()


def test_write_scores_writes_float32_values_as_the_exact_double(tmp_path):
    path = tmp_path / "out.tsv"
    value = np.array([0.1], dtype=np.float32)
    cli.write_scores(path, ["p"], ["ACDEFGHIK"], value, value, value)
    assert read_table(path)[1][3:6] == ["0.10000000149011612"] * 3


@pytest.mark.parametrize(("length", "note"), [(8, "ok"), (25, "ok"), (26, LONG_NOTE), (50, LONG_NOTE)])
def test_write_scores_marks_peptides_longer_than_25(tmp_path, length, note):
    path = tmp_path / "out.tsv"
    zero = np.zeros(1)
    cli.write_scores(path, ["p"], ["A" * length], zero, zero, zero)
    assert read_table(path)[1][-1] == note


def test_write_scores_never_overwrites(tmp_path):
    path = tmp_path / "out.tsv"
    path.write_text("keep me", encoding="utf-8")
    zero = np.zeros(1)
    with pytest.raises(FileExistsError):
        cli.write_scores(path, ["p"], ["ACDEFGHIK"], zero, zero, zero)
    assert path.read_text(encoding="utf-8") == "keep me"


def test_output_columns_and_notes():
    assert list(cli.OUT_COLUMNS) == OUT_COLUMNS
    assert cli.NOTE_OK == "ok"
    assert cli.NOTE_LONG == LONG_NOTE
    assert list(cli.RECORDED_PACKAGES) == RECORDED


def test_package_versions():
    versions = cli.package_versions(("numpy", "no_such_package_for_the_tests"))
    assert versions == {"numpy": np.__version__, "no_such_package_for_the_tests": None}
    assert list(cli.package_versions()) == RECORDED


def test_load_frozen_tables_reads_the_three_files(job):
    ruler, lora_config, bmf_params = cli.load_frozen_tables(job.model_dir)
    assert ruler == {"lora": {"mean": 0.5, "std": 2.0}, "bmf": {"mean": -0.25, "std": 1.5}}
    assert lora_config == {"r": 6, "alpha": 20, "dropout": 0.125}
    assert sorted(bmf_params) == sorted(
        ["n_features", "scaler_mean", "scaler_scale", "coef", "coef_dtype", "intercept", "intercept_dtype"]
    )
    assert all(isinstance(value, np.ndarray) for value in bmf_params.values())
    os.remove(job.model_dir / "bmf" / "bmf_v1.npz")  # fails on Windows while the file is still open


def test_load_frozen_tables_refuses_pickled_arrays(job):
    with open(job.model_dir / "bmf" / "bmf_v1.npz", "wb") as f:
        np.savez(f, coef=np.array([object()], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        cli.load_frozen_tables(job.model_dir)


# ---------------------------------------------------------------- require_gpu (fake torch module)


def test_require_gpu_without_cuda_exits_with_status_2(monkeypatch, capsys):
    install_fake_torch(monkeypatch, available=False)
    with pytest.raises(SystemExit) as caught:
        REAL_REQUIRE_GPU()
    assert caught.value.code == 2
    assert capsys.readouterr().out == "CUDA is not available: this scorer needs a GPU\n"


def test_require_gpu_reports_the_device_and_returns_its_name(monkeypatch, capsys):
    install_fake_torch(monkeypatch, free_gib=20.0, total_gib=24.0)
    assert REAL_REQUIRE_GPU() == "Fake GPU 9000"
    assert capsys.readouterr().out == "GPU Fake GPU 9000, 20.0 of 24.0 GiB free; torch 9.9.9\n"


@pytest.mark.parametrize(("free_gib", "warns"), [(5.9, True), (6.0, False), (20.0, False)])
def test_require_gpu_warns_below_6_gib_free(monkeypatch, capsys, free_gib, warns):
    install_fake_torch(monkeypatch, free_gib=free_gib)
    REAL_REQUIRE_GPU()
    assert ("warning: less than 6 GiB GPU memory free" in capsys.readouterr().out) is warns


# ---------------------------------------------------------------- score_on_gpu (fake esmc module)


def test_score_on_gpu_runs_embedding_then_the_six_checkpoints(monkeypatch, bmf_params, tmp_path):
    seqs = ["ACDEFGHIK", "KLMNPQRSTV", "WYACDEFGHIK"]
    rng = np.random.default_rng(31)
    emb, b3 = rng.normal(size=(3, 6)).astype(np.float32), rng.normal(size=(3, 4)).astype(np.float32)
    params = bmf_params(6, 4, seed=32)
    ruler = {"lora": {"mean": 0.5, "std": 2.0}, "bmf": {"mean": -0.25, "std": 1.5}}
    lora_config = {"r": 8.0, "alpha": 16, "dropout": 0.05}
    esmc_dir, model_dir = tmp_path / "esmc", tmp_path / "model"
    names = [f"lora_s{seed}_e{epoch}.pt" for seed in (101, 102) for epoch in (3, 4, 5)]
    per_checkpoint = {name: rng.normal(size=3) for name in names}
    events = []

    class FakeEmbedder:
        def __init__(self, folder):
            events.append(("embedder", folder))

        def embed(self, seqs, order, batch):
            events.append(("embed", list(seqs), order, batch))
            return emb

        def close(self):
            events.append(("close",))

    class FakeLoraScorer:
        def __init__(self, folder, r, alpha, dropout):
            events.append(("scorer", folder, r, alpha, dropout))
            self.current = None

        def load(self, path):
            events.append(("load", Path(path)))
            self.current = Path(path).name

        def logits(self, seqs, order, batch):
            events.append(("logits", list(seqs), order, batch))
            return per_checkpoint[self.current]

    def fake_b3_features(seqs):
        events.append(("b3", list(seqs)))
        return b3

    fake_esmc = types.SimpleNamespace(Embedder=FakeEmbedder, LoraScorer=FakeLoraScorer)
    monkeypatch.setattr(amp_classifier, "esmc", fake_esmc, raising=False)
    monkeypatch.setattr(cli, "b3_features", fake_b3_features)

    e1, lora, bmf = REAL_SCORE_ON_GPU(seqs, esmc_dir, model_dir, lora_config, params, ruler, "given", 5)

    expected_events = [
        ("b3", seqs),
        ("embedder", esmc_dir),
        ("embed", seqs, "given", 5),
        ("close",),
        ("scorer", esmc_dir, 8, 16, 0.05),
    ]
    for name in names:
        expected_events += [("load", model_dir / "lora" / name), ("logits", seqs, "given", 5)]
    assert events == expected_events
    assert isinstance(events[4][2], int)
    assert lora.tolist() == pytest.approx(np.mean([per_checkpoint[n] for n in names], axis=0).tolist(), abs=1e-13)
    assert bmf.dtype == np.float64
    x = (np.hstack([emb, b3]).astype(np.float64) - params["scaler_mean"]) / params["scaler_scale"]
    assert bmf == pytest.approx(x @ params["coef"].ravel() + params["intercept"][0], rel=1e-4, abs=1e-5)
    z_lora = (lora - 0.5) / (2.0 + 1e-12)
    z_bmf = (bmf + 0.25) / (1.5 + 1e-12)
    assert e1 == pytest.approx((z_lora + z_bmf) / 2, abs=1e-12)


# ---------------------------------------------------------------- failures before the GPU: exit status 2


def test_an_existing_output_file_is_refused_and_left_alone(job, capsys):
    job.out.write_text("keep me", encoding="utf-8")
    assert exits(job.argv, capsys) == f"refusing to overwrite {job.out}\n"
    assert job.out.read_text(encoding="utf-8") == "keep me"
    assert not job.meta.exists()


def test_an_existing_meta_file_is_refused_and_left_alone(job, capsys):
    job.meta.write_text("keep me", encoding="utf-8")
    assert exits(job.argv, capsys) == f"refusing to overwrite {job.out}\n"
    assert job.meta.read_text(encoding="utf-8") == "keep me"
    assert not job.out.exists()


def test_the_overwrite_check_comes_before_anything_is_read(job, tmp_path, capsys):
    job.out.write_text("keep me", encoding="utf-8")
    argv = with_option(with_option(job.argv, "--input", tmp_path / "nope.fasta"), "--model-dir", tmp_path / "nope")
    assert exits(argv, capsys).startswith("refusing to overwrite")


def test_a_missing_output_folder_is_refused_before_anything_is_read(job, tmp_path, capsys):
    folder = tmp_path / "no_such_folder"
    job.input.write_bytes(b"")  # an input error, if the input were looked at first
    out = exits(with_option(job.argv, "--out", folder / "result.tsv"), capsys)
    assert out == f"the folder of --out does not exist: {folder.resolve()}\n"
    assert not folder.exists()


def test_an_output_folder_that_is_a_file_is_refused(job, capsys):
    out = exits(with_option(job.argv, "--out", job.input / "result.tsv"), capsys)
    assert out == f"the folder of --out does not exist: {job.input.resolve()}\n"


def test_an_output_name_without_a_folder_is_written_to_the_current_folder(job, gpu, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cli.main(with_option(job.argv, "--out", "relative_result.tsv"))
    assert (tmp_path / "relative_result.tsv").is_file()
    assert (tmp_path / "relative_result.tsv.meta.json").is_file()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "input error: empty input file"),
        (b"foo\tbar\n1\t2\n", "input error: a table input needs the columns id (or row_id) and sequence"),
        (b">a\nACDEFGHIK\n>a\nKLMNPQRST\n", "input error: ids are not unique"),
        (b">a\nACDEFGH\n", "input error: 1 sequence(s) cannot be scored"),
        (b">a\nACDEFGHIX\n", "letters outside the 20 standard amino acids"),
        (b">a\n" + b"A" * 51 + b"\n", "length 51 outside 8..50"),
        (b">a\xe9\nACDEFGHIK\n", "input error: "),
    ],
    ids=["empty", "no_columns", "duplicate_ids", "too_short", "bad_letter", "too_long", "not_utf8"],
)
def test_input_errors_are_reported_with_status_2(job, capsys, content, message):
    job.input.write_bytes(content)
    assert message in exits(job.argv, capsys)
    nothing_written(job)


def test_a_missing_input_file_is_an_input_error(job, tmp_path, capsys):
    argv = with_option(job.argv, "--input", tmp_path / "nope.fasta")
    assert exits(argv, capsys).startswith("input error: ")
    nothing_written(job)


def test_more_than_20000_rows_are_refused(job, capsys):
    job.input.write_text("".join(f">r{k}\nACDEFGHIK\n" for k in range(20_001)), encoding="utf-8")
    assert "input error: more than 20,000 rows" in exits(job.argv, capsys)


@pytest.mark.parametrize("name", NINE)
def test_a_missing_model_file_is_named(job, capsys, name):
    (job.model_dir / name).unlink()
    out = exits(job.argv, capsys)
    assert out.startswith("model folder incomplete, missing: ")
    assert Path(name).name in out
    nothing_written(job)


def test_all_missing_model_files_are_listed(job, capsys):
    shutil.rmtree(job.model_dir / "lora")
    out = exits(job.argv, capsys)
    assert out.count("lora_s") == 6


def test_a_model_folder_that_does_not_exist_is_incomplete(job, tmp_path, capsys):
    argv = with_option(job.argv, "--model-dir", tmp_path / "no_model_here")
    assert exits(argv, capsys).startswith("model folder incomplete")


def test_the_input_is_checked_before_the_model_folder(job, tmp_path, capsys):
    job.input.write_bytes(b"")
    argv = with_option(job.argv, "--model-dir", tmp_path / "no_model_here")
    assert "input error" in exits(argv, capsys)


def test_a_missing_compare_file_is_refused_before_the_gpu(job, tmp_path, capsys):
    expected = tmp_path / "no_such_expected.tsv"
    assert exits([*job.argv, "--compare", str(expected)], capsys) == f"--compare file not found: {expected}\n"
    nothing_written(job)


def test_a_compare_path_that_is_a_folder_is_refused(job, tmp_path, capsys):
    assert exits([*job.argv, "--compare", str(tmp_path)], capsys) == f"--compare file not found: {tmp_path}\n"
    nothing_written(job)


def test_the_compare_file_is_checked_before_the_model_folder(job, tmp_path, capsys):
    argv = [*with_option(job.argv, "--model-dir", tmp_path / "no_model_here"), "--compare", str(tmp_path / "nope.tsv")]
    assert exits(argv, capsys).startswith("--compare file not found: ")


@pytest.mark.parametrize("make_wrong", ["delete", "directory"])
def test_missing_esmc_weights_file_is_reported(job, capsys, make_wrong):
    weights = job.esmc_dir / "model.safetensors"
    weights.unlink()
    if make_wrong == "directory":
        weights.mkdir()
    assert exits(job.argv, capsys) == f"no model.safetensors in --esmc-dir {job.esmc_dir}\n"
    nothing_written(job)


def test_esmc_weights_with_another_hash_are_refused(job, capsys, esmc_dir):
    out = exits(job.argv, capsys)
    fake_digest = hashlib.sha256((esmc_dir / "model.safetensors").read_bytes()).hexdigest()
    assert out.startswith("9 model files match SHA256SUMS.txt\n")
    assert "ESM-C weights hash differs from the one E1 was trained with:" in out
    assert f"  got  {fake_digest}" in out
    assert f"  want {ESMC_WEIGHTS_SHA256}" in out
    assert "--skip-esmc-hash" in out
    assert "ESM-C weights hash matches" not in out
    nothing_written(job)


def test_no_cuda_stops_the_run_with_status_2(job, monkeypatch, weights_match, capsys):
    monkeypatch.setattr(cli, "require_gpu", REAL_REQUIRE_GPU)
    install_fake_torch(monkeypatch, available=False)
    out = exits(job.argv, capsys)
    assert out.endswith("CUDA is not available: this scorer needs a GPU\n")
    nothing_written(job)


# ---------------------------------------------------------------- the model folder against the manifest


def test_missing_manifest_stops_the_run(job, capsys):
    (job.pack / MANIFEST_NAME).unlink()
    manifest_error(job.argv, capsys, "no SHA256SUMS.txt next to the model folder")
    nothing_written(job)


@pytest.mark.parametrize("name", NINE)
def test_changed_model_file_stops_the_run(job, flip_byte, capsys, name):
    flip_byte(job.model_dir / name)
    manifest_error(job.argv, capsys, f"model file missing or changed: model/{name}")
    nothing_written(job)


@pytest.mark.parametrize("name", NINE)
def test_model_file_that_the_manifest_does_not_list_stops_the_run(job, capsys, name):
    manifest = job.pack / MANIFEST_NAME
    kept = [line for line in manifest.read_text(encoding="utf-8").splitlines() if not line.endswith(f"model/{name}")]
    manifest.write_text("\n".join(kept) + "\n", encoding="utf-8")
    manifest_error(job.argv, capsys, f"does not list the model file.*{re.escape(name)}")
    nothing_written(job)


def test_the_folder_that_is_loaded_is_the_folder_that_is_checked(job, flip_byte, capsys):
    sibling = job.pack / "model_tampered"
    shutil.copytree(job.model_dir, sibling)
    flip_byte(sibling / "lora" / "lora_s101_e5.pt")
    manifest_error(with_option(job.argv, "--model-dir", sibling), capsys, "model/lora/lora_s101_e5.pt")


def test_an_intact_copy_next_to_the_manifest_is_accepted(job, gpu, capsys):
    sibling = job.pack / "model_copy"
    shutil.copytree(job.model_dir, sibling)
    cli.main(with_option(job.argv, "--model-dir", sibling))
    assert gpu.calls[0].model_dir == sibling
    assert "9 model files match SHA256SUMS.txt" in capsys.readouterr().out


def test_the_frozen_tables_are_read_before_the_gpu_is_touched(job):
    (job.pack / MANIFEST_NAME).unlink()
    (job.model_dir / "reference_stats.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        cli.main([*job.argv, "--skip-esmc-hash"])
    nothing_written(job)


def test_skip_esmc_hash_does_not_excuse_a_changed_model_file(job, flip_byte, capsys):
    flip_byte(job.model_dir / "reference_stats.json")
    manifest_error([*job.argv, "--skip-esmc-hash"], capsys, "reference_stats.json")


def test_manifest_mismatch_exits_with_status_2(job, flip_byte):
    flip_byte(job.model_dir / "reference_stats.json")
    result = run_module(job.argv, job.pack.parent)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    message = "model check failed: model file missing or changed: model/reference_stats.json\n"
    assert message in result.stdout + result.stderr


# ---------------------------------------------------------------- torch stays out until the GPU stage


def test_failures_before_the_gpu_do_not_import_the_gpu_stack(job, tmp_path):
    existing = tmp_path / "already_there.tsv"
    existing.write_text("x", encoding="utf-8")
    scenarios = [
        with_option(job.argv, "--out", existing),
        with_option(job.argv, "--input", tmp_path / "nope.fasta"),
        with_option(job.argv, "--model-dir", tmp_path / "no_model_here"),
        job.argv,  # the fake ESM-C file does not have the trained hash
    ]
    script = (
        "import json, sys\n"
        "from amp_classifier import cli\n"
        "for argv in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        cli.main(argv)\n"
        "    except SystemExit as stop:\n"
        "        print('exit', stop.code)\n"
        "gpu_stack = {'torch', 'esm', 'peft', 'transformers'}\n"
        "print('imported', sorted({name.split('.')[0] for name in sys.modules} & gpu_stack))\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, json.dumps(scenarios)],
        cwd=tmp_path,
        env=subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert [line for line in lines if line.startswith("exit")] == ["exit 2"] * 4
    assert lines[-1] == "imported []"


def test_module_entry_point_prints_the_usage(tmp_path):
    result = run_module(["--help"], tmp_path)
    assert result.returncode == 0
    assert result.stdout.startswith("usage: score-e1")


def test_module_entry_point_exits_with_status_2_on_a_refused_run(job):
    job.out.write_text("keep me", encoding="utf-8")
    result = run_module(job.argv, job.pack.parent)
    assert result.returncode == 2
    assert result.stdout == f"refusing to overwrite {job.out}\n"


# ---------------------------------------------------------------- environment


def test_main_keeps_the_hugging_face_libraries_offline(job, capsys):
    job.out.write_text("x", encoding="utf-8")
    exits(job.argv, capsys)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"


def test_main_does_not_override_what_the_user_set(job, monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    job.out.write_text("x", encoding="utf-8")
    exits(job.argv, capsys)
    assert os.environ["HF_HUB_OFFLINE"] == "0"


# ---------------------------------------------------------------- the whole run with a fake GPU stage


def test_a_run_writes_the_table_in_input_order(job, gpu):
    cli.main(job.argv)
    rows = read_table(job.out)
    e1, lora, bmf = fake_scores(len(job.ids))
    assert rows[0] == OUT_COLUMNS
    assert len(rows) == 1 + len(job.ids)
    assert {len(row) for row in rows} == {7}
    for k, row in enumerate(rows[1:]):
        assert row[:3] == [job.ids[k], job.seqs[k], str(len(job.seqs[k]))]
        assert row[3:6] == [repr(float(e1[k])), repr(float(lora[k])), repr(float(bmf[k]))]
        assert (float(row[3]), float(row[4]), float(row[5])) == (e1[k], lora[k], bmf[k])
        assert row[6] == ("ok" if len(job.seqs[k]) <= 25 else LONG_NOTE)
    assert rows[-1][6] == LONG_NOTE
    assert rows[1][6] == "ok"


def test_the_scoring_stage_gets_what_main_read_and_the_defaults(job, gpu):
    cli.main(job.argv)
    (call,) = gpu.calls
    assert call.seqs == job.seqs
    assert call.esmc_dir == job.esmc_dir
    assert call.model_dir == job.model_dir
    assert call.lora_config == {"r": 6, "alpha": 20, "dropout": 0.125}
    assert call.ruler == {"lora": {"mean": 0.5, "std": 2.0}, "bmf": {"mean": -0.25, "std": 1.5}}
    assert call.bmf_keys == sorted(
        ["n_features", "scaler_mean", "scaler_scale", "coef", "coef_dtype", "intercept", "intercept_dtype"]
    )
    assert (call.order, call.batch) == ("sorted", 32)


def test_order_and_batch_size_are_passed_on(job, gpu):
    cli.main([*job.argv, "--order", "given", "--batch", "5"])
    assert (gpu.calls[0].order, gpu.calls[0].batch) == ("given", 5)


def test_the_steps_are_printed_in_order(job, gpu, capsys):
    cli.main(job.argv)
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        "9 model files match SHA256SUMS.txt",
        "ESM-C weights hash matches",
        "GPU Fake GPU 1, 20.0 of 24.0 GiB free; torch 0.0",
    ]
    assert re.fullmatch(rf"scored {len(job.ids)} sequences in \d+ s -> {re.escape(str(job.out))}", lines[3])
    assert len(lines) == 4


def test_the_meta_file_has_these_keys_in_this_order(job, gpu):
    cli.main([*job.argv, "--batch", "7"])
    text = job.meta.read_text(encoding="utf-8")
    meta = json.loads(text)
    assert list(meta) == META_KEYS
    assert text.startswith('{\n  "n": 6,\n  "order": "sorted",\n  "batch": 7,\n')
    assert text.endswith("}\n")
    assert meta["n"] == len(job.ids)
    assert (meta["order"], meta["batch"]) == ("sorted", 7)
    assert isinstance(meta["seconds"], float)
    assert meta["seconds"] >= 0
    assert meta["input_sha256"] == hashlib.sha256(job.input.read_bytes()).hexdigest()
    assert meta["esmc_dir"] == str(job.esmc_dir)
    assert meta["model_dir"] == str(job.model_dir)
    assert meta["gpu"] == "Fake GPU 1"
    assert meta["python"] == sys.version.split()[0]
    assert list(meta["versions"]) == RECORDED
    assert meta["versions"]["numpy"] == np.__version__
    assert meta["note"] == (
        "E1 is read on the frozen reference ruler; it is not a probability; thresholds are not validated on this ruler"
    )


def test_a_second_run_with_the_same_output_is_refused_and_changes_nothing(job, gpu, capsys):
    cli.main(job.argv)
    table, meta = job.out.read_bytes(), job.meta.read_bytes()
    capsys.readouterr()
    assert exits(job.argv, capsys) == f"refusing to overwrite {job.out}\n"
    assert (job.out.read_bytes(), job.meta.read_bytes()) == (table, meta)
    assert len(gpu.calls) == 1


def test_an_output_that_appears_during_scoring_is_not_overwritten(job, gpu, monkeypatch):
    def score_and_meanwhile_create_the_output(seqs, *rest):
        job.out.write_text("someone else's file", encoding="utf-8")
        return fake_scores(len(seqs))

    monkeypatch.setattr(cli, "score_on_gpu", score_and_meanwhile_create_the_output)
    with pytest.raises(FileExistsError):
        cli.main(job.argv)
    assert job.out.read_text(encoding="utf-8") == "someone else's file"
    assert not job.meta.exists()


def test_a_meta_file_that_appears_during_scoring_is_not_overwritten(job, gpu, monkeypatch):
    def score_and_meanwhile_create_the_meta_file(seqs, *rest):
        job.meta.write_text("someone else's file", encoding="utf-8")
        return fake_scores(len(seqs))

    monkeypatch.setattr(cli, "score_on_gpu", score_and_meanwhile_create_the_meta_file)
    with pytest.raises(FileExistsError):
        cli.main(job.argv)
    assert job.meta.read_text(encoding="utf-8") == "someone else's file"


def test_a_failed_scoring_run_leaves_no_output_behind(job, gpu, monkeypatch):
    def broken(*args):
        raise RuntimeError("non-finite features")

    monkeypatch.setattr(cli, "score_on_gpu", broken)
    with pytest.raises(RuntimeError, match="non-finite"):
        cli.main(job.argv)
    nothing_written(job)


def test_skip_esmc_hash_without_a_manifest_warns_and_goes_on(job, gpu, capsys, hashed):
    (job.pack / MANIFEST_NAME).unlink()
    cli.main([*job.argv, "--skip-esmc-hash"])
    out = capsys.readouterr().out
    assert out.startswith("WARNING: no SHA256SUMS.txt next to the model folder")
    assert "the model files were NOT hash-checked" in out
    assert "ESM-C weights hash matches" not in out
    assert job.esmc_dir / "model.safetensors" not in hashed
    assert job.out.exists()
    assert job.meta.exists()


def test_skip_esmc_hash_with_a_manifest_still_checks_the_model_files(job, gpu, capsys, hashed):
    cli.main([*job.argv, "--skip-esmc-hash"])
    assert capsys.readouterr().out.startswith("9 model files match SHA256SUMS.txt\n")
    assert job.esmc_dir / "model.safetensors" not in hashed


def test_without_the_flag_the_weights_are_hashed(job, gpu, hashed):
    cli.main(job.argv)
    assert job.esmc_dir / "model.safetensors" in hashed


# ---------------------------------------------------------------- --compare


@pytest.fixture
def first_run(job, gpu, capsys):
    """Run once; the table it wrote is what the later runs compare with."""
    cli.main(job.argv)
    capsys.readouterr()
    return read_table(job.out)


def write_rows(path, rows):
    path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    return path


def second_run_argv(job, expected, *extra, out_name="second.tsv"):
    return [*with_option(job.argv, "--out", job.out.with_name(out_name)), "--compare", str(expected), *extra]


def test_compare_with_an_earlier_run_is_ok(job, first_run, capsys):
    cli.main(second_run_argv(job, job.out))
    out = capsys.readouterr().out
    assert f"compare with {job.out}: 6 sequences, max |dE1| = 0, mean = 0, Spearman = 1.000000" in out
    assert out.splitlines()[-1] == "COMPARE OK (max difference <= 0.05)"
    assert read_table(job.out.with_name("second.tsv")) == first_run


def test_the_row_order_of_the_expected_table_does_not_matter(job, first_run, capsys):
    shuffled = write_rows(job.out.with_name("shuffled.tsv"), [first_run[0], *reversed(first_run[1:])])
    cli.main(second_run_argv(job, shuffled))
    assert "COMPARE OK" in capsys.readouterr().out


def test_compare_beyond_the_tolerance_exits_with_status_3_after_writing_the_outputs(job, first_run, capsys):
    first_run[1][3] = repr(float(first_run[1][3]) + 1.0)
    expected = write_rows(job.out.with_name("expected.tsv"), first_run)
    out = exits(second_run_argv(job, expected), capsys, code=3)
    assert "COMPARE FAILED (max difference > 0.05): check the environment (see README)" in out
    second = job.out.with_name("second.tsv")
    assert second.exists()
    assert Path(str(second) + ".meta.json").exists()


def test_tol_decides_whether_a_difference_counts(job, first_run, capsys):
    first_run[1][3] = repr(float(first_run[1][3]) + 0.5)
    expected = write_rows(job.out.with_name("expected.tsv"), first_run)
    cli.main(second_run_argv(job, expected, "--tol", "0.6", out_name="loose.tsv"))
    assert "COMPARE OK (max difference <= 0.6)" in capsys.readouterr().out
    exits(second_run_argv(job, expected, "--tol", "0.4", out_name="tight.tsv"), capsys, code=3)


def test_compare_with_a_changed_sequence_exits_with_status_3(job, first_run, capsys):
    first_run[2][1] = "W" * len(first_run[2][1])
    expected = write_rows(job.out.with_name("expected.tsv"), first_run)
    out = exits(second_run_argv(job, expected), capsys, code=3)
    assert f"COMPARE FAILED: for 1 id(s) the sequence in {expected} differs" in out
    assert "['pep1']" in out


def test_compare_with_a_repeated_id_exits_with_status_3_in_one_line(job, first_run, capsys):
    expected = write_rows(job.out.with_name("expected.tsv"), [*first_run, first_run[1]])
    out = exits(second_run_argv(job, expected), capsys, code=3)
    assert out.splitlines()[-1] == (
        f"COMPARE FAILED: the expected table {expected} lists these ids more than once "
        "(whether or not their values agree): ['pep0']"
    )
    assert out.count("COMPARE FAILED") == 1
    second = job.out.with_name("second.tsv")
    assert second.exists()
    assert Path(str(second) + ".meta.json").exists()


def test_compare_with_a_value_that_is_not_a_number_exits_with_status_3_in_one_line(job, first_run, capsys):
    first_run[1][3] = "not-a-number"
    expected = write_rows(job.out.with_name("expected.tsv"), first_run)
    out = exits(second_run_argv(job, expected), capsys, code=3)
    assert out.splitlines()[-1].startswith("COMPARE FAILED: could not convert string to float")
    assert out.count("COMPARE FAILED") == 1


def test_compare_with_other_ids_exits_with_status_3(job, first_run, capsys):
    expected = write_rows(job.out.with_name("expected.tsv"), first_run[:-1])
    out = exits(second_run_argv(job, expected), capsys, code=3)
    assert "COMPARE FAILED: the ids of" in out


# ---------------------------------------------------------------- --batch


@pytest.mark.parametrize("batch", ["0", "-1", "-32"])
def test_a_batch_size_below_one_is_refused_before_the_gpu(job, gpu, capsys, batch):
    with pytest.raises(SystemExit) as caught:
        cli.main([*job.argv, "--batch", batch])
    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"score-e1: error: argument --batch: must be >= 1, got {batch}\n" in captured.err
    assert gpu.calls == []
    nothing_written(job)


@pytest.mark.parametrize("batch", ["many", "1.5", ""])
def test_a_batch_size_that_is_not_a_whole_number_keeps_the_usual_message(job, gpu, capsys, batch):
    with pytest.raises(SystemExit) as caught:
        cli.main([*job.argv, "--batch", batch])
    assert caught.value.code == 2
    assert f"score-e1: error: argument --batch: invalid int value: {batch!r}\n" in capsys.readouterr().err
    assert gpu.calls == []


def test_the_smallest_batch_size_is_one(job, gpu):
    cli.main([*job.argv, "--batch", "1"])
    assert gpu.calls[0].batch == 1


# ---------------------------------------------------------------- non-ASCII ids, the meta file, ragged columns

# ids with a Chinese character, accented Latin letters and a character outside the Basic Multilingual Plane
NON_ASCII_IDS = ["\u80bd_01", "caf\u00e9_\u00e9", "\U00020000_x"]


@pytest.mark.parametrize("kind", ["fasta", "table"])
def test_non_ascii_ids_survive_the_run_and_the_comparison_with_an_earlier_run(job, gpu, capsys, kind):
    seqs = job.seqs[: len(NON_ASCII_IDS)]
    if kind == "fasta":
        text = "".join(f">{i} fictional\n{s}\n" for i, s in zip(NON_ASCII_IDS, seqs, strict=True))
    else:
        text = "id\tsequence\n" + "".join(f"{i}\t{s}\n" for i, s in zip(NON_ASCII_IDS, seqs, strict=True))
    job.input.write_bytes(text.encode("utf-8"))
    cli.main(job.argv)
    raw = job.out.read_bytes()
    assert raw.startswith(b"id\tsequence\t")  # UTF-8 without a byte order mark
    assert "\u80bd_01".encode() in raw
    rows = read_table(job.out)
    assert [row[0] for row in rows[1:]] == NON_ASCII_IDS
    assert [row[1] for row in rows[1:]] == seqs
    assert json.loads(job.meta.read_text(encoding="utf-8"))["n"] == 3
    capsys.readouterr()
    cli.main(second_run_argv(job, job.out))
    assert capsys.readouterr().out.splitlines()[-1] == "COMPARE OK (max difference <= 0.05)"
    assert read_table(job.out.with_name("second.tsv")) == rows


@pytest.mark.parametrize(("order", "batch"), [("given", 5), ("sorted", 9)])
def test_the_meta_file_records_the_order_and_batch_size_from_the_command_line(job, gpu, order, batch):
    cli.main([*job.argv, "--order", order, "--batch", str(batch)])
    meta = json.loads(job.meta.read_text(encoding="utf-8"))
    assert (meta["order"], meta["batch"]) == (order, batch)
    assert (gpu.calls[0].order, gpu.calls[0].batch) == (order, batch)


@pytest.mark.parametrize("short", ["ids", "seqs", "e1", "lora", "bmf"])
def test_write_scores_refuses_columns_of_unequal_length(tmp_path, short):
    columns = {
        "ids": ["p1", "p2"],
        "seqs": ["ACDEFGHIK", "KLMNPQRST"],
        "e1": np.zeros(2),
        "lora": np.zeros(2),
        "bmf": np.zeros(2),
    }
    columns[short] = columns[short][:1]
    with pytest.raises(ValueError):
        cli.write_scores(tmp_path / "out.tsv", **columns)
