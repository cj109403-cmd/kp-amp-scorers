"""SHA-256 checks of the model folder (against the pack's manifest) and of the ESM-C weights."""

import hashlib
import shutil
from pathlib import Path

import pytest

from amp_classifier.integrity import (
    ESMC_WEIGHTS_SHA256,
    MANIFEST_NAME,
    MODEL_PREFIX,
    sha256_file,
    verify_model_files,
)

NINE_FILES_OK = "9 model files match SHA256SUMS.txt"


@pytest.fixture
def pack(tmp_path, make_pack):
    return make_pack(tmp_path / "pack")


@pytest.fixture
def model(pack):
    return pack / "model"


def copy_model(pack, name):
    """A sibling of model/ with the same files; the manifest next to it still describes model/."""
    target = pack / name
    shutil.copytree(pack / "model", target)
    return target


def drop_manifest_lines(pack, ending):
    manifest = pack / MANIFEST_NAME
    kept = [line for line in manifest.read_text(encoding="utf-8").splitlines() if not line.endswith(ending)]
    manifest.write_text("\n".join(kept) + "\n", encoding="utf-8")


def test_constants():
    assert MANIFEST_NAME == "SHA256SUMS.txt"
    assert MODEL_PREFIX == "model/"
    assert ESMC_WEIGHTS_SHA256 == "526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce"


# ---------------------------------------------------------------- sha256_file


def test_sha256_of_known_contents(tmp_path):
    empty, abc = tmp_path / "empty", tmp_path / "abc"
    empty.write_bytes(b"")
    abc.write_bytes(b"abc")
    assert sha256_file(empty) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_file(abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("chunk_size", [1, 7, 4096, 1 << 22])
def test_sha256_does_not_depend_on_the_chunk_size(tmp_path, chunk_size):
    data = bytes(range(256)) * 41
    path = tmp_path / "data.bin"
    path.write_bytes(data)
    assert sha256_file(str(path), chunk_size) == hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- verify_model_files


def test_intact_model_folder_passes(model):
    assert verify_model_files(model) == NINE_FILES_OK


def test_intact_model_folder_passes_with_the_required_list(model, model_files):
    assert verify_model_files(model, model_files) == NINE_FILES_OK


def test_files_that_are_not_loaded_are_not_required(model, model_files):
    (model / "extra_notes.txt").write_text("not in the manifest", encoding="utf-8")
    assert verify_model_files(model, model_files) == NINE_FILES_OK


def test_non_model_manifest_lines_are_ignored(pack, model):
    assert "0" * 64 in (pack / MANIFEST_NAME).read_text(encoding="utf-8")
    assert verify_model_files(model) == NINE_FILES_OK


def test_blank_manifest_lines_are_skipped(pack, model):
    manifest = pack / MANIFEST_NAME
    manifest.write_text("\n\n" + manifest.read_text(encoding="utf-8").replace("\n", "\n\n"), encoding="utf-8")
    assert verify_model_files(model) == NINE_FILES_OK


def test_relative_model_dir_argument(pack, monkeypatch):
    monkeypatch.chdir(pack)
    assert verify_model_files("model") == NINE_FILES_OK
    assert verify_model_files("./model/") == NINE_FILES_OK


def test_the_model_folder_may_be_the_current_directory(model, monkeypatch):
    monkeypatch.chdir(model)
    assert verify_model_files(".") == NINE_FILES_OK


@pytest.mark.parametrize("name", ["LORA_CONFIG.json", "lora/lora_s101_e3.pt", "bmf/bmf_v1.npz"])
def test_changed_file_in_the_original_folder_is_detected(model, flip_byte, name):
    flip_byte(model / name)
    with pytest.raises(ValueError) as caught:
        verify_model_files(model)
    assert str(caught.value) == f"model file missing or changed: model/{name}"


def test_missing_file_in_the_original_folder_is_detected(model):
    (model / "reference_stats.json").unlink()
    with pytest.raises(ValueError, match="model file missing or changed: model/reference_stats.json"):
        verify_model_files(model)


# the folder that is passed in is the folder that is checked, not a fixed ../model


def test_tampered_sibling_folder_is_detected(pack, flip_byte):
    sibling = copy_model(pack, "model_tampered")
    flip_byte(sibling / "lora" / "lora_s102_e4.pt")
    with pytest.raises(ValueError, match="lora/lora_s102_e4.pt"):
        verify_model_files(sibling)


def test_sibling_folder_with_a_deleted_file_is_detected(pack):
    sibling = copy_model(pack, "model_incomplete")
    (sibling / "bmf" / "bmf_v1.npz").unlink()
    with pytest.raises(ValueError, match="bmf/bmf_v1.npz"):
        verify_model_files(sibling)


def test_intact_sibling_copy_passes(pack):
    assert verify_model_files(copy_model(pack, "model_copy")) == NINE_FILES_OK


def test_copy_in_a_folder_without_a_manifest_fails_loudly(tmp_path, model):
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(model, elsewhere / "model")
    with pytest.raises(ValueError, match="no SHA256SUMS.txt next to the model folder"):
        verify_model_files(elsewhere / "model")


def test_missing_manifest_can_be_allowed_explicitly_with_a_loud_warning(tmp_path, model, model_files):
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(model, elsewhere / "model")
    message = verify_model_files(elsewhere / "model", model_files, allow_missing_manifest=True)
    assert message.startswith("WARNING")
    assert "NOT hash-checked" in message


def test_the_opt_out_only_matters_when_the_manifest_is_missing(pack, flip_byte, model_files):
    sibling = copy_model(pack, "model_tampered")
    flip_byte(sibling / "reference_stats.json")
    with pytest.raises(ValueError, match="reference_stats.json"):
        verify_model_files(sibling, model_files, allow_missing_manifest=True)


def test_manifest_without_any_model_line_fails(pack, model):
    (pack / MANIFEST_NAME).write_text(f"{'0' * 64}  README.md\n{'1' * 64}  code/score_e1.py\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at all"):
        verify_model_files(model)


@pytest.mark.parametrize("name", ["reference_stats.json", "lora/lora_s102_e5.pt"])
def test_loaded_file_that_the_manifest_does_not_list_fails(pack, model, model_files, name):
    drop_manifest_lines(pack, f"model/{name}")
    with pytest.raises(ValueError, match=f"does not list the model file.*{name}"):
        verify_model_files(model, model_files)


def test_a_manifest_that_lists_less_is_fine_when_nothing_is_required(pack, model):
    drop_manifest_lines(pack, "model/reference_stats.json")
    assert verify_model_files(model) == "8 model files match SHA256SUMS.txt"


# ---------------------------------------------------------------- details of the manifest and of the folder


def test_a_manifest_with_windows_line_endings_is_read(pack, model, model_files):
    manifest = pack / MANIFEST_NAME
    manifest.write_bytes(manifest.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
    data = manifest.read_bytes()
    assert data.count(b"\n") == data.count(b"\r\n") > 0  # every line really ends in CR LF
    assert verify_model_files(model, model_files) == NINE_FILES_OK


def test_manifest_lines_of_white_space_only_are_skipped(pack, model, model_files):
    manifest = pack / MANIFEST_NAME
    manifest.write_text("   \n" + manifest.read_text(encoding="utf-8") + "\t\n  \n", encoding="utf-8")
    assert verify_model_files(model, model_files) == NINE_FILES_OK


def test_manifest_lines_whose_path_only_contains_model_slash_are_not_model_files(pack, model, model_files):
    manifest = pack / MANIFEST_NAME
    with open(manifest, "a", encoding="utf-8", newline="") as f:
        f.write(f"{'2' * 64}  docs/model/notes.txt\n")
        f.write(f"{'3' * 64}  old_model/LORA_CONFIG.json\n")
    assert verify_model_files(model, model_files) == NINE_FILES_OK


def test_current_behaviour_an_upper_case_digest_in_the_manifest_counts_as_a_changed_file(pack, model):
    manifest = pack / MANIFEST_NAME
    lines = manifest.read_text(encoding="utf-8").splitlines()
    k = next(k for k, line in enumerate(lines) if line.endswith("  model/LORA_CONFIG.json"))
    digest, name = lines[k].split("  ", 1)
    assert digest != digest.upper()  # a real digest has letters among its hex digits
    lines[k] = f"{digest.upper()}  {name}"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        verify_model_files(model)
    assert str(caught.value) == "model file missing or changed: model/LORA_CONFIG.json"


@pytest.mark.parametrize("name", ["LORA_CONFIG.json", "lora/lora_s101_e3.pt"])
def test_a_folder_in_the_place_of_a_model_file_counts_as_missing(model, name):
    (model / name).unlink()
    (model / name).mkdir()
    with pytest.raises(ValueError) as caught:
        verify_model_files(model)
    assert str(caught.value) == f"model file missing or changed: model/{name}"


# ---------------------------------------------------------------- the manifest of this repository


def test_the_manifest_lines_of_the_two_example_files_match_the_files_in_examples():
    root = Path(__file__).resolve().parents[1]
    example_files = ["examples/example_expected_output.tsv", "examples/example_input.fasta"]
    absent = [rel for rel in [MANIFEST_NAME, *example_files] if not (root / rel).is_file()]
    if absent:
        pytest.skip(f"not a full source checkout (these files are not next to the tests: {absent})")
    listed = {}
    for line in (root / MANIFEST_NAME).read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        if rel.startswith("examples/"):
            listed[rel] = digest
    assert sorted(listed) == example_files
    for rel, digest in listed.items():
        assert len(digest) == 64
        assert sha256_file(root / rel) == digest, rel
