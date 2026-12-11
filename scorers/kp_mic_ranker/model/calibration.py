"""Map a fixed equal-weight residue/threshold rank in [0,1] to its A-development hit estimate."""
import argparse
import json
import math
import numbers
from pathlib import Path

DEFAULT_MODEL=Path(__file__).resolve().with_name('equal_logistic.json')


class EqualRankCalibrator:
    """Logistic map from the equal-weight rank in [0, 1] to the development hit probability:
    p = 1 / (1 + exp(-(intercept + slope * (rank - .5)))), with a strictly positive slope."""

    def __init__(self, intercept, slope):
        self.intercept=float(intercept)
        self.slope=float(slope)
        if not math.isfinite(self.intercept) or not math.isfinite(self.slope) or self.slope<=0:
            raise ValueError("Expected finite intercept and strictly positive rank slope.")

    @classmethod
    def from_file(cls, model=DEFAULT_MODEL):
        """Load the JSON bundle; ValueError unless it is the schema, window, threshold and centring this module implements."""
        p=json.loads(Path(model).read_text(encoding="utf8"))
        if (p.get("schema")!="kmic-a-equal-logistic-v1" or p.get("length_window")!=[10,20]
            or p.get("threshold_um")!=16 or p.get("source_score")!="residue_threshold_equal"
            or p.get("centering")!=.5):
            raise ValueError("Unsupported calibration bundle.")
        return cls(p["intercept"],p["slope_on_equal_rank"])

    def predict_one(self, equal_rank, length):
        """Probability for one peptide. length (integer in 10-20) is only checked against the window; the curve does not use it."""
        if (isinstance(length,bool) or not isinstance(length,numbers.Real) or not math.isfinite(length)
            or not 10 <= length <= 20 or int(length)!=length):
            raise ValueError("Peptide length must be an integer in [10,20].")
        if (isinstance(equal_rank,bool) or not isinstance(equal_rank,numbers.Real)
            or not math.isfinite(equal_rank) or not 0 <= equal_rank <= 1):
            raise ValueError("Equal rank must be a finite number in [0,1].")
        z=self.intercept+self.slope*(float(equal_rank)-.5)
        if z>=0:
            return 1/(1+math.exp(-z))
        e=math.exp(z)
        return e/(1+e)

    def predict_batch(self,equal_ranks,lengths):
        """predict_one over aligned sequences of ranks and lengths; returns a list."""
        ranks=list(equal_ranks);sizes=list(lengths)
        if len(ranks)!=len(sizes):
            raise ValueError("Scores and lengths must contain the same number of rows.")
        return [self.predict_one(x,n) for x,n in zip(ranks,sizes)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score",type=float,required=True,help="Equal blend of trained residue-rank and threshold midpercentiles")
    p.add_argument("--length",type=int,required=True,help="Integer peptide length, 10 through 20")
    p.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    a=p.parse_args()
    try:
        value=EqualRankCalibrator.from_file(a.model).predict_one(a.score,a.length)
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    print(json.dumps({"development_hit_probability":value},allow_nan=False))


if __name__=="__main__":
    main()
