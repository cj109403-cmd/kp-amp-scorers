"""Sequence-only synthesis QC for a linear peptide with a free N terminus.

Only uppercase one-letter symbols of the standard 20 residues are accepted.
The caller must establish L stereochemistry, a linear backbone and reduced
cysteines separately. The letters alone do not encode those properties.
Flags are review heuristics. Thresholds do not predict MIC or synthesis yield.

Hydrophobic descriptors use the raw Kyte-Doolittle hydropathy scale
(J. Mol. Biol. 157, 105-132, 1982). For an ideal alpha helix the moment is
abs(sum(h[j] * exp(i*j*100 degrees))) / length using that same scale.
Charge uses independent ionizable groups with fixed model pKa values.
See SIDE_PKA and the terminal constants below. pI is where modeled charge
crosses zero; the search interval is pH 0 to 14. A missing finite crossing
is explicit in pi_status. C-terminal AMD neutralizes the alpha carboxyl.
"""

import argparse
import json
import math
from collections import Counter
from itertools import groupby


HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
HYDROPHOBIC = frozenset("AILMFVWC")
SIDE_PKA = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1,
            "H": 6.0, "K": 10.5, "R": 12.5}
N_TERMINAL_PKA = 8.0
C_TERMINAL_PKA = 3.1

# Inclusive review cutoffs for this template.
IDENTICAL_RUN_LIMIT = 4
HYDROPHOBIC_RUN_LIMIT = 5
FRACTION_LOW, FRACTION_HIGH = 0.20, 0.70
CHARGE_HIGH = 6.0
PI_LOW, PI_HIGH = 4.0, 11.0


def _check_window(min_length, max_length):
    if (type(min_length) is not int or type(max_length) is not int
            or min_length < 1 or min_length > max_length):
        raise ValueError("The deployment window requires integers: 1 <= min_length <= max_length.")


def _charge(counts, c_term, ph):
    positive = 1.0 / (1.0 + 10.0 ** (ph - N_TERMINAL_PKA))
    negative = 0.0 if c_term == "AMD" else 1.0 / (1.0 + 10.0 ** (C_TERMINAL_PKA - ph))
    for aa in "HKR":
        positive += counts[aa] / (1.0 + 10.0 ** (ph - SIDE_PKA[aa]))
    for aa in "DECY":
        negative += counts[aa] / (1.0 + 10.0 ** (SIDE_PKA[aa] - ph))
    return positive - negative


def _isoelectric_point(counts, c_term):
    if c_term == "AMD" and not any(counts[aa] for aa in "DECY"):
        return None, "no_finite_root"
    low, high = 0.0, 14.0
    if _charge(counts, c_term, low) < 0:
        return None, "below_0"
    if _charge(counts, c_term, high) > 0:
        return None, "above_14"
    for _ in range(52):
        mid = (low + high) / 2
        if _charge(counts, c_term, mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2, "in_range"


def _hydrophobic_moment(sequence):
    turn = math.radians(100)
    x = math.fsum(HYDROPATHY[aa] * math.cos(i * turn) for i, aa in enumerate(sequence))
    y = math.fsum(HYDROPATHY[aa] * math.sin(i * turn) for i, aa in enumerate(sequence))
    return math.hypot(x, y) / len(sequence)


def assess_peptide(sequence, c_term="free", *, min_length=10, max_length=20):
    """Return sequence validity, inclusive window membership, metrics and review flags.

    c_term accepts exactly 'free' and 'AMD'. Invalid chemistry leaves the
    charge and pI missing; valid sequence-only metrics remain available.
    Invalid sequences have no metrics and no window classification. Fields
    remain present in both cases. Invalid window configuration raises ValueError.
    """
    _check_window(min_length, max_length)
    metrics = dict(charge_ph7=None, hydrophobic_fraction=None,
                   mean_hydropathy=None, hydrophobic_moment_100=None,
                   approx_pi=None, pi_status="unavailable",
                   longest_identical_run=None, longest_hydrophobic_run=None)
    flags = []

    def flag(code, reason):
        flags.append({"code": code, "reason": reason})

    seq_ok = isinstance(sequence, str) and bool(sequence) and all(aa in HYDROPATHY for aa in sequence)
    term_ok = isinstance(c_term, str) and c_term in ("free", "AMD")
    length = len(sequence) if isinstance(sequence, str) else None
    result = {
        "sequence": sequence if isinstance(sequence, str) else None,
        "c_term": c_term if isinstance(c_term, str) else None,
        "sequence_valid": seq_ok, "c_term_valid": term_ok, "length": length,
        "in_window": min_length <= length <= max_length if seq_ok else None,
        "metrics": metrics, "flags": flags,
    }
    if not term_ok:
        flag("invalid_c_term", "C 端形式须为 free（游离酸）或 AMD（酰胺化）。")
    if not seq_ok:
        flag("invalid_sequence", "序列须非空，且每一位均为标准二十种残基的大写字母；请核对大小写、空格与非标准符号。")
        return result
    if length < min_length:
        flag("length_below_window", f"长度 {length} aa，低于部署窗下界 {min_length} aa。")
    if length > max_length:
        flag("length_above_window", f"长度 {length} aa，高于部署窗上界 {max_length} aa。")

    counts = Counter(sequence)
    repeats = max(sum(1 for _ in residues) for _, residues in groupby(sequence))
    stretches = groupby(sequence, key=HYDROPHOBIC.__contains__)
    longest_hydrophobic = max((sum(1 for _ in residues)
                               for hydrophobic, residues in stretches if hydrophobic), default=0)
    fraction = sum(counts[aa] for aa in HYDROPHOBIC) / length
    metrics.update(
        hydrophobic_fraction=fraction,
        mean_hydropathy=math.fsum(HYDROPATHY[aa] for aa in sequence) / length,
        hydrophobic_moment_100=_hydrophobic_moment(sequence),
        longest_identical_run=repeats, longest_hydrophobic_run=longest_hydrophobic,
    )
    if repeats >= IDENTICAL_RUN_LIMIT:
        flag("repeat_run", f"相同残基最长连续 {repeats} 位；请复核重复段的偶联及缺失产物风险。")
    if longest_hydrophobic >= HYDROPHOBIC_RUN_LIMIT:
        flag("hydrophobic_run", f"疏水残基连续 {longest_hydrophobic} 位；请复核局部聚集和溶解性。")
    if fraction >= FRACTION_HIGH:
        flag("hydrophobic_fraction_high", f"AILMFVWC 占比 {fraction:.1%}，达到高疏水提醒线 {FRACTION_HIGH:.0%}；请复核溶解性。")
    if fraction <= FRACTION_LOW:
        flag("hydrophobic_fraction_low", f"AILMFVWC 占比 {fraction:.1%}，达到低疏水提醒线 {FRACTION_LOW:.0%}；请复核纯化时的反相保留。")
    if counts["C"]:
        flag("oxidation_c", f"含 {counts['C']} 个 C；按还原态游离巯基计算，需留意氧化及二硫键副产物。")
    if counts["M"]:
        flag("oxidation_m", f"含 {counts['M']} 个 M，需留意硫醚氧化。")
    if "DG" in sequence:
        flag("aspartimide_dg", "含 Asp-Gly（DG），合成时需复核天冬酰亚胺副反应。")
    if "DP" in sequence:
        flag("acid_labile_dp", "含 Asp-Pro（DP），需复核酸性处理时肽键断裂风险。")

    if term_ok:
        charge = _charge(counts, c_term, 7.0)
        pi, status = _isoelectric_point(counts, c_term)
        metrics.update(charge_ph7=charge, approx_pi=pi, pi_status=status)
        if charge >= CHARGE_HIGH:
            flag("charge_high", f"pH 7.0 近似净电荷 {charge:+.2f}，达到高正电荷提醒线 +{CHARGE_HIGH:g}。")
        if status == "no_finite_root":
            flag("pi_extreme", "模型内只有可带正电的基团，电荷从正侧趋近零，无有限 pI。")
        elif status != "in_range":
            bound = "低于 0" if status == "below_0" else "高于 14"
            flag("pi_extreme", f"模型 pI {bound}，超出计算区间。")
        elif pi <= PI_LOW or pi >= PI_HIGH:
            flag("pi_extreme", f"近似 pI 为 {pi:.2f}，达到极端 pI 提醒线（≤{PI_LOW:g} 或 ≥{PI_HIGH:g}）。")
    return result


# Arbitrary strings constructed for branch coverage, with no MIC labels.
DEMO_CASES = (
    ("in_window", "AVTNSQEYRL", "free"),
    ("short", "AVTN", "free"),
    ("long", "AVTNSQEYRLAVTNSQEYRLQ", "free"),
    ("repeat", "AGGGGQSTVL", "free"),
    ("amidated", "AVTNSQEYRL", "AMD"),
    ("sensitive_sites", "MCDGDPSQTA", "free"),
)


def main():
    parser = argparse.ArgumentParser(description="仅用输入序列与 C 端形式进行合成和物化复核，输出 JSON。")
    parser.add_argument("sequence", nargs="?", help="仅接受标准大写氨基酸字母；省略时显示人工样例。")
    parser.add_argument("--c-term", default="free", metavar="{free,AMD}", help="C 端形式，默认为 free。")
    parser.add_argument("--min-length", type=int, default=10, help="部署窗下界（含）。")
    parser.add_argument("--max-length", type=int, default=20, help="部署窗上界（含）。")
    parser.add_argument("--demo", action="store_true", help="运行内置人工样例。")
    args = parser.parse_args()
    if args.demo and args.sequence is not None:
        parser.error("请在 --demo 与单条序列中选择一种输入方式。")
    try:
        if args.sequence is None:
            output = [{"example": label, **assess_peptide(seq, term,
                       min_length=args.min_length, max_length=args.max_length)}
                      for label, seq, term in DEMO_CASES]
        else:
            output = assess_peptide(args.sequence, args.c_term,
                                    min_length=args.min_length, max_length=args.max_length)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
