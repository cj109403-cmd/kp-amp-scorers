# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Runner for the published amPEPpy random-forest model with a load-time compatibility patch for newer scikit-learn; --selfcheck re-derives the stored out-of-bag predictions.
# Inputs  : --input FASTA --out TSV, or --selfcheck; the amPEPpy repository (env AMPEPPY_REPO or <KP>/data_raw/ampeppy/20261201/repo).
# Outputs : TSV with id, ampeppy_prob_AMP, ampeppy_label, note.
# Runs from this pack alone: no (needs the amPEPpy repository)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 72c25cd62adcdbf8
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Runner for the published amPEPpy random-forest model (pretrained_models/amPEP.model), with a load-time compatibility patch.

Why a wrapper: the pickled forest was written by an old scikit-learn; the WSL env 'amp-esmc' has scikit-learn 1.9.1.
Features are computed by amPEPpy's own score() function (imported from the repo, unchanged).
Model loading: the file was audited first (scripts/pickle_audit.py: only sklearn RandomForestClassifier / DecisionTreeClassifier /
Tree + numpy arrays).  If the plain pickle.load fails because the tree node array lacks fields that newer scikit-learn expects,
a restricted unpickler adds the missing field(s) with value 0 (= 'missing values go right', which cannot matter because
the features here never contain NaN).  Nothing else is changed.

--selfcheck: re-derive the stored out-of-bag predictions of the pretrained forest from the repo's own training data
(positives + 'proplen.subsample' negatives, seed 2012, as the README says) and compare with clf.oob_decision_function_.
If this matches, feature extraction, column order and tree semantics under the new scikit-learn are all reproduced.

Run (WSL):  <python of the amp-esmc env> -I run_ampeppy.py --selfcheck
            <python of the amp-esmc env> -I run_ampeppy.py --input x.fasta --out y.tsv
"""
import sys, os, io, pickle, argparse, warnings, tempfile, hashlib
import numpy as np
import pandas as pd

REPO = os.environ.get("AMPEPPY_REPO", os.path.join(os.environ.get("KP", "external"), "data_raw/ampeppy/20261201/repo"))
MODEL = REPO + "/pretrained_models/amPEP.model"
sys.path.insert(0, REPO)
from amPEPpy import amPEP  # noqa: E402  (repo module; score() is used unchanged)
import sklearn  # noqa: E402


def load_model(path, verbose=True):
    raw = open(path, "rb").read()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            clf = pickle.loads(raw)
            how = "plain pickle.loads"
        except Exception as e:  # noqa
            if verbose:
                print("plain load failed:", repr(e)[:300], file=sys.stderr)
            from sklearn.tree import _tree
            import numpy.core.multiarray as _unused  # noqa: F401

            NODE_DTYPE = _tree.NODE_DTYPE if hasattr(_tree, "NODE_DTYPE") else None

            class PatchedTree(_tree.Tree):
                def __setstate__(self, state):
                    st = dict(state)
                    nodes = st["nodes"]
                    want = np.dtype(self._expected_dtype())
                    if nodes.dtype != want:
                        new = np.zeros(nodes.shape, dtype=want)
                        for name in nodes.dtype.names:
                            new[name] = nodes[name]
                        st["nodes"] = new
                    return super().__setstate__(st)

                @staticmethod
                def _expected_dtype():
                    return NODE_DTYPE

            class U(pickle.Unpickler):
                def find_class(self, module, name):
                    if (module, name) == ("sklearn.tree._tree", "Tree"):
                        return PatchedTree
                    if module.split(".")[0] not in ("sklearn", "numpy", "collections", "builtins", "copyreg", "_codecs"):
                        raise pickle.UnpicklingError(f"blocked global {module}.{name}")
                    return super().find_class(module, name)

            clf = U(io.BytesIO(raw)).load()
            how = "restricted unpickler with node-dtype patch"
    if verbose:
        msgs = sorted({str(x.message)[:140] for x in w})
        print("model load:", how, "| sklearn", sklearn.__version__, "| n warnings:", len(w), "| distinct:", msgs, file=sys.stderr)
    return clf, how


def features_from_fasta(path):
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:  # score() writes <date>_scored_features.csv into cwd -> keep it out of the project
        os.chdir(td)
        try:
            with open(path) as fh:
                df = amPEP.score(fh)
        finally:
            os.chdir(cwd)
    return df


def selfcheck(clf):
    from sklearn.utils import shuffle
    from sklearn.ensemble._forest import _generate_unsampled_indices
    with open(REPO + "/training_data/M_model_train_AMP_sequence.numbered.fasta") as fh, tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd(); os.chdir(td)
        try:
            pos = amPEP.score(fh)
        finally:
            os.chdir(cwd)
    with open(REPO + "/training_data/M_model_train_nonAMP_sequence.numbered.proplen.subsample.fasta") as fh, tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd(); os.chdir(td)
        try:
            neg = amPEP.score(fh)
        finally:
            os.chdir(cwd)
    pos["classi"] = 1; neg["classi"] = 0
    tr = pd.concat([pos, neg])
    tr = shuffle(tr, random_state=2012)
    X = tr.drop(columns=["classi"]); y = tr["classi"].values
    print("training matrix", X.shape, "n_estimators", len(clf.estimators_), "stored oob_score_", getattr(clf, "oob_score_", None))
    # (1) in-bag accuracy of the loaded forest
    P = clf.predict_proba(X)
    acc = float(((P[:, 1] > 0.5).astype(int) == y).mean())
    print(f"SELFCHECK in-bag accuracy on training data: {acc:.4f}")
    # (2) exact reproduction of the stored OOB decision function
    n = X.shape[0]
    oob = np.zeros((n, 2)); cnt = np.zeros(n)
    Xv = X.values.astype(np.float32)
    for est in clf.estimators_:
        idx = _generate_unsampled_indices(est.random_state, n, n, None)  # (random_state, n_samples, n_samples_bootstrap, sample_weight)
        oob[idx] += est.predict_proba(Xv[idx])
        cnt[idx] += 1
    oob = oob / np.maximum(cnt, 1)[:, None]
    ref = clf.oob_decision_function_
    d = np.abs(oob - ref)
    print(f"SELFCHECK OOB reproduction: max_abs_diff={np.nanmax(d):.3g}  mean_abs_diff={np.nanmean(d):.3g}  "
          f"class agreement={float((oob.argmax(1) == ref.argmax(1)).mean()):.4f}  oob-acc(mine)={float((oob.argmax(1) == y).mean()):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--input"); ap.add_argument("--out")
    a = ap.parse_args()
    clf, how = load_model(MODEL)
    print("model sha256", hashlib.sha256(open(MODEL, "rb").read()).hexdigest(), file=sys.stderr)
    if a.selfcheck:
        selfcheck(clf)
        return
    df = features_from_fasta(a.input)
    P = clf.predict_proba(df)
    with open(a.out, "w") as f:
        f.write("id\tampeppy_prob_AMP\tampeppy_label\tnote\n")
        for i, p in zip(df.index, P):
            f.write(f"{i}\t{p[1]:.6f}\t{'AMP' if p[1] > 0.5 else 'nonAMP'}\t\n")
    print("wrote", a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
