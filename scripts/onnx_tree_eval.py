# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Dependency-free reader and evaluator for ONNX TreeEnsembleClassifier models (what a scikit-learn forest becomes after skl2onnx); used only by run_macrel.py.
# Inputs  : a gzipped ONNX file (via run_macrel.py).
# Outputs : class scores (library).
# Runs from this pack alone: yes as a library (needs Macrel's model file to be useful)
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = 76651a37acac5321
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Minimal, dependency-free reader + evaluator for ONNX 'TreeEnsembleClassifier' models (what scikit-learn forests become after
skl2onnx).  Written because 'onnxruntime' is NOT installed on this machine and we were told not to install packages.

Scope: only what Macrel's AMP.onnx needs: ModelProto -> GraphProto -> nodes -> TreeEnsembleClassifier attributes.
Semantics follow the ONNX operator spec (ai.onnx.ml TreeEnsembleClassifier): per tree, start at node id 0,
BRANCH_LEQ goes to the 'true' child when x <= threshold, leaves add their class weights, scores are SUMMED over trees,
post_transform NONE.  The result is validated against Macrel's own shipped expected outputs (tests/peptides/expected.prediction)
in run_macrel.py --validate; nothing here is trusted until that check passes.
"""
import struct, gzip
import numpy as np


def _varint(b, i):
    r = 0; s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80:
            return r, i
        s += 7


def parse(b):
    """-> list of (field_number, wire_type, value); value is int (varint/fixed) or bytes (length-delimited)"""
    out = []; i = 0; n = len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v = b[i:i + 8]; i += 8
        elif w == 2:
            ln, i = _varint(b, i); v = bytes(b[i:i + ln]); i += ln
        elif w == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"unsupported wire type {w}")
        out.append((f, w, v))
    return out


def _packed_varints(v):
    r = []; i = 0
    while i < len(v):
        x, i = _varint(v, i); r.append(x)
    return r


def _sint(x):  # int64 two's complement
    return x - (1 << 64) if x >= (1 << 63) else x


def parse_attribute(buf):
    name = None; typ = None; f = None; i = None; s = None
    floats = []; ints = []; strings = []
    for fn, w, v in parse(buf):
        if fn == 1: name = v.decode()
        elif fn == 20: typ = v
        elif fn == 2: f = struct.unpack("<f", v)[0]
        elif fn == 3: i = _sint(v)
        elif fn == 4: s = v
        elif fn == 7:
            if w == 2: floats += list(struct.unpack("<%df" % (len(v) // 4), v))
            else: floats.append(struct.unpack("<f", v)[0])
        elif fn == 8:
            if w == 2: ints += [_sint(x) for x in _packed_varints(v)]
            else: ints.append(_sint(v))
        elif fn == 9: strings.append(v.decode())
    return name, dict(type=typ, f=f, i=i, s=s, floats=floats, ints=ints, strings=strings)


def load_onnx_nodes(raw):
    """returns list of dicts {op_type, domain, inputs, outputs, attrs}"""
    graph = None
    for fn, w, v in parse(raw):
        if fn == 7: graph = v
    assert graph is not None, "no graph in model"
    nodes = []
    for fn, w, v in parse(graph):
        if fn == 1:
            d = dict(op_type=None, domain="", inputs=[], outputs=[], attrs={})
            for f2, w2, v2 in parse(v):
                if f2 == 1: d["inputs"].append(v2.decode())
                elif f2 == 2: d["outputs"].append(v2.decode())
                elif f2 == 4: d["op_type"] = v2.decode()
                elif f2 == 7: d["domain"] = v2.decode()
                elif f2 == 5:
                    k, a = parse_attribute(v2); d["attrs"][k] = a
            nodes.append(d)
    return nodes


class TreeEnsemble:
    def __init__(self, node):
        a = node["attrs"]
        self.classlabels = a["classlabels_strings"]["strings"] or [str(x) for x in a["classlabels_int64s"]["ints"]]
        self.post = (a.get("post_transform", {}).get("s") or b"NONE").decode()
        ids = np.array(a["nodes_nodeids"]["ints"]); tr = np.array(a["nodes_treeids"]["ints"])
        feat = np.array(a["nodes_featureids"]["ints"]); val = np.array(a["nodes_values"]["floats"], dtype=np.float32)
        tn = np.array(a["nodes_truenodeids"]["ints"]); fnode = np.array(a["nodes_falsenodeids"]["ints"])
        modes = a["nodes_modes"]["strings"]
        self.n_nodes = len(ids)
        assert all(len(x) == self.n_nodes for x in (tr, feat, val, tn, fnode, modes))
        self.trees = sorted(set(tr.tolist()))
        # per tree: dict node_id -> (mode, feat, val, true, false)
        self.tree_nodes = {t: {} for t in self.trees}
        for k in range(self.n_nodes):
            self.tree_nodes[int(tr[k])][int(ids[k])] = (modes[k], int(feat[k]), val[k], int(tn[k]), int(fnode[k]))
        # leaf weights
        cw = a["class_weights"]["floats"]; ci = a["class_ids"]["ints"]; cn = a["class_nodeids"]["ints"]; ct = a["class_treeids"]["ints"]
        self.leaf = {}
        for t, n, c, w in zip(ct, cn, ci, cw):
            self.leaf.setdefault((t, n), []).append((c, w))
        self.n_classes = len(self.classlabels)
        self.class_id_set = sorted(set(ci))
        self.base_values = a.get("base_values", {}).get("floats", [])
        self.agg = (a.get("aggregate_function", {}).get("s") or b"SUM") if False else None
        # arrays for vectorised evaluation
        self._compile()

    def _compile(self):
        # flatten to arrays with global node index
        self.gidx = {}
        k = 0
        for t in self.trees:
            for nid in self.tree_nodes[t]:
                self.gidx[(t, nid)] = k; k += 1
        N = k
        self.mode = np.empty(N, dtype=object); self.feat = np.zeros(N, dtype=np.int64); self.val = np.zeros(N, dtype=np.float32)
        self.tnode = np.zeros(N, dtype=np.int64); self.fnode = np.zeros(N, dtype=np.int64)
        self.is_leaf = np.zeros(N, dtype=bool)
        self.leafw = np.zeros((N, self.n_classes), dtype=np.float64)
        for (t, nid), g in self.gidx.items():
            mode, f, v, tn, fn = self.tree_nodes[t][nid]
            self.mode[g] = mode; self.feat[g] = f; self.val[g] = v
            self.is_leaf[g] = (mode == "LEAF")
            if mode != "LEAF":
                self.tnode[g] = self.gidx[(t, tn)]; self.fnode[g] = self.gidx[(t, fn)]
            for c, w in self.leaf.get((t, nid), []):
                self.leafw[g, c] += w
        self.roots = np.array([self.gidx[(t, 0)] for t in self.trees])

    def predict_scores(self, X):
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        scores = np.zeros((n, self.n_classes), dtype=np.float64)
        modes = set(self.mode[~self.is_leaf].tolist())
        assert modes <= {"BRANCH_LEQ", "BRANCH_LT", "BRANCH_GT", "BRANCH_GTE", "BRANCH_EQ", "BRANCH_NEQ"}, modes
        for r in self.roots:
            cur = np.full(n, r, dtype=np.int64)
            active = ~self.is_leaf[cur]
            while active.any():
                idx = np.nonzero(active)[0]
                c = cur[idx]
                x = X[idx, self.feat[c]]
                v = self.val[c]
                m = self.mode[c]
                go = np.zeros(len(idx), dtype=bool)
                for mm in set(m.tolist()):
                    sel = (m == mm)
                    if mm == "BRANCH_LEQ": go[sel] = x[sel] <= v[sel]
                    elif mm == "BRANCH_LT": go[sel] = x[sel] < v[sel]
                    elif mm == "BRANCH_GT": go[sel] = x[sel] > v[sel]
                    elif mm == "BRANCH_GTE": go[sel] = x[sel] >= v[sel]
                    elif mm == "BRANCH_EQ": go[sel] = x[sel] == v[sel]
                    elif mm == "BRANCH_NEQ": go[sel] = x[sel] != v[sel]
                cur[idx] = np.where(go, self.tnode[c], self.fnode[c])
                active = ~self.is_leaf[cur]
            scores += self.leafw[cur]
        return scores


def load_tree_classifier_from_gz(path):
    raw = gzip.open(path, "rb").read()
    nodes = load_onnx_nodes(raw)
    tcs = [n for n in nodes if n["op_type"] == "TreeEnsembleClassifier"]
    return nodes, tcs, raw
