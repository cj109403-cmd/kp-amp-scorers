import hashlib
from pathlib import Path
import numpy as np

DIMS = (1152,320,1024,28)
NAMES = ("esmc","pepbert","prott5","phys")
VERSION = "kmic02-rbf-hit-rank-v1"


class HitRanker:
    """The score is an empirical activity percentile relative to the 490 original A training entities."""
    def __init__(self,arrays):
        self.arrays=arrays
        if str(arrays["schema"])!=VERSION or tuple(arrays["dims"].tolist())!=DIMS:
            raise ValueError("Unsupported hit-rank schema")
        if not (arrays["bandwidth"].item()>0 and np.isfinite(arrays["alpha"]).all()):
            raise ValueError("Invalid RBF model")
        if len(arrays["alpha"])!=len(arrays["basis_diag"]):
            raise ValueError("Basis length mismatch")
        for name,d in zip(NAMES,DIMS):
            if (arrays[name+"_mean"].shape!=(d,) or arrays[name+"_scale"].shape!=(d,) or
                arrays[name+"_basis"].shape!=(len(arrays["alpha"]),d) or np.any(arrays[name+"_scale"]<=0)):
                raise ValueError("Invalid scaling/basis shape")
        ref=arrays["reference_rounded"]
        if ref.ndim!=1 or not len(ref) or not np.isfinite(ref).all() or np.any(np.diff(ref)<0):
            raise ValueError("Invalid percentile reference")

    @classmethod
    def load(cls,path,expected_sha256=None):
        p=Path(path)
        if expected_sha256 is not None and hashlib.sha256(p.read_bytes()).hexdigest()!=expected_sha256:
            raise ValueError("Model checksum mismatch")
        with np.load(p,allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        return cls(arrays)

    def score_raw(self,embeddings,phys):
        if isinstance(embeddings,dict):
            embeddings=[embeddings[n] for n in NAMES[:3]]
        matrices=[*embeddings,phys]
        if len(matrices)!=len(DIMS):raise ValueError("Need all three model embeddings plus phys")
        n=len(matrices[0]);nb=len(self.arrays["alpha"])
        cross=np.zeros((n,nb));diag=np.zeros(n)
        for name,d,mat in zip(NAMES,DIMS,matrices):
            z=np.asarray(mat,dtype=np.float64)
            if z.shape!=(n,d) or not np.isfinite(z).all():raise ValueError("Invalid feature matrix for "+name)
            z=(z-self.arrays[name+"_mean"])/self.arrays[name+"_scale"]
            b=self.arrays[name+"_basis"]
            cross_part=(z@b.T)/d
            diag_part=np.einsum("ij,ij->i",z,z)/d
            if name=="phys":
                cross=.9*cross+.1*cross_part;diag=.9*diag+.1*diag_part
            else:
                cross+=cross_part/3;diag+=diag_part/3
        ds=np.maximum(0.,diag[:,None]+self.arrays["basis_diag"][None,:]-2*cross)
        return np.exp(-ds/self.arrays["bandwidth"].item())@self.arrays["alpha"]

    def score(self,embeddings,phys):
        raw=self.score_raw(embeddings,phys)
        ref=self.arrays["reference_rounded"];v=np.round(raw,int(self.arrays["cdf_decimals"]))
        return (np.searchsorted(ref,v,side="left")+np.searchsorted(ref,v,side="right"))/(2*len(ref))
