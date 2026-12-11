# ======================== PACK HEADER (added when this file was prepared for upload) ========================
# Purpose : Pure-python banded edit distance, 3-mer index and the 'same family' rule (exact / <=3 edits / identity >= 0.8) used for homology isolation.
# Inputs  : none (library).
# Outputs : none (library).
# Runs from this pack alone: yes
# Original : file of the same name in the frozen evaluation folder; sha256 of the original = b21f0b624624fcd8
# Edits    : only paths (made relative / configurable) and this header; listed in PROVENANCE.md.
# ==========================================================================================================================
"""Pure-python edit-distance helpers (copied verbatim from s3_isolation_v2.py; that script cross-checked them against edlib results on 175 sequences: 0 mismatches)."""
import collections
def ed_le(a, b, k):
    la, lb = len(a), len(b)
    if abs(la - lb) > k: return -1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ca = a[i - 1]; cur = [i] + [0] * lb; mn = i
        for j in range(1, lb + 1):
            v = prev[j - 1] + (ca != b[j - 1]); w = prev[j] + 1
            if w < v: v = w
            w = cur[j - 1] + 1
            if w < v: v = w
            cur[j] = v
            if v < mn: mn = v
        if mn > k: return -1
        prev = cur
    return prev[lb] if prev[lb] <= k else -1

def by_len(seqs):
    d = collections.defaultdict(list)
    for s in seqs:
        if s.isalpha(): d[len(s)].append(s)
    return d
def kfrac(m, frac): return max(3, int(frac * m + 1e-9))
def scan(q, byl, frac):
    """best (min edit distance, best identity, nearest) among library sequences within kfrac(max len, frac) edits."""
    L = len(q); best_d = None; best_id = 0.0; ref = None
    for n in range(max(1, L - 12), L + 13):
        m = max(L, n); k = kfrac(m, frac)
        if abs(n - L) > k: continue
        for r in byl.get(n, ()):
            d = ed_le(q, r, k)
            if d != -1:
                if best_d is None or d < best_d: best_d, ref = d, r
                idv = 1 - d / m
                if idv > best_id: best_id = idv
    return best_d, best_id, ref
def kmers(s): return {s[i:i + 3] for i in range(len(s) - 2)}
class Index:
    def __init__(self, seqs, maxlen=60):
        self.seqs = [s for s in seqs if s.isalpha() and len(s) <= maxlen]; self.inv = collections.defaultdict(list)
        for i, s in enumerate(self.seqs):
            for km in kmers(s): self.inv[km].append(i)
        self.byl = by_len(self.seqs)
    def scan(self, q, frac=0.2):
        L = len(q); qk = kmers(q); kq = kfrac(L + 4, frac); need = len(qk) - 3 * kq
        if need <= 0: return scan(q, self.byl, frac)
        cnt = collections.Counter()
        for km in qk:
            for i in self.inv.get(km, ()): cnt[i] += 1
        best_d = None; best_id = 0.0; ref = None
        for i, c in cnt.items():
            if c < need: continue
            r = self.seqs[i]; m = max(L, len(r)); k = kfrac(m, frac)
            d = ed_le(q, r, k)
            if d != -1:
                if best_d is None or d < best_d: best_d, ref = d, r
                if 1 - d / m > best_id: best_id = 1 - d / m
        return best_d, best_id, ref
def fail(seq, exact, d, idv): return int(exact or (d is not None and d <= 3) or idv >= 0.8 - 1e-9)

