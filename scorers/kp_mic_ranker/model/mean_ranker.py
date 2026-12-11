"""NumPy-only scoring from an exported mean residual model and aligned peptide inputs."""
import numpy as np
SEEDS=(104729,130363)
VIEWS=("esmc","pepbert","prott5","phys")
DIMS=(1152,320,1024,28)  # feature width of each view in VIEWS
RESIDUE_DIM=1152         # ESM-C hidden size of the per-residue arrays
RESIDUAL_CAP=.35         # the per-peptide residue correction is squashed into (-RESIDUAL_CAP, RESIDUAL_CAP) by tanh
MIN_COSINE=.999          # the pooled ESM-C input must match the mean of its residues at least this well

def teacher_predict(emb,phys,weights):
    """Linear teacher score (phys_rank): standardised ESM-C, PepBERT, ProtT5 and phys features times their coefficients."""
    if len(emb)!=3:raise ValueError("Expected ESM-C, PepBERT and ProtT5 views")
    n=len(phys);s=np.full(n,float(weights["phys_rank_intercept"]))
    for key,arr,size in zip(VIEWS,[*emb,phys],DIMS):
        arr=np.asarray(arr,dtype=np.float64)
        if arr.shape!=(n,size) or not np.isfinite(arr).all():raise ValueError("Invalid "+key+" features")
        s+=((arr-weights[key+"_mean"])/weights[key+"_scale"])@weights[key+"_phys_rank_coef"]
    return s

def score_numpy(residues,emb,phys,weights):
    """Predict from a pickle-free NPZ. 'residues' are per-entity final ESM-C residue-only arrays.

    Returns phys_rank (the teacher score), mean_<seed> (teacher plus that seed's residue correction) and mean_mean2,
    the average of the two seeds that model.score_many uses as the raw score."""
    base=teacher_predict(emb,phys,weights);phys=np.asarray(phys)
    if len(residues)!=len(base) or not np.isin(phys[:,-1],[0.,1.]).all():raise ValueError("Invalid row/terminal alignment")
    if not len(base):raise ValueError("Cannot score an empty batch")
    values={s:[] for s in SEEDS}
    for i,r in enumerate(residues):
        h=np.asarray(r,dtype=np.float32)
        if h.ndim!=2 or h.shape[1]!=RESIDUE_DIM or not len(h) or not np.isfinite(h).all():raise ValueError("Invalid residue layer")
        avg=np.mean(h,axis=0);ref=np.asarray(emb[0][i]);den=np.linalg.norm(avg)*np.linalg.norm(ref)
        if not den>0 or float(avg@ref)/den<MIN_COSINE:raise ValueError("Residues and ESM pooled input are not aligned")
        n=len(h);pos=np.arange(n);u=2*pos/max(1,n-1)-1
        z=h@weights["pca_components"].T
        z-=weights["pca_mean"]@weights["pca_components"].T
        z/=weights["pca_scale"]
        x=np.column_stack([z,u,u*u,pos<3,pos>=n-3]).astype(np.float32)
        for s in SEEDS:
            prefix=f"s{s}_"
            channel=np.tanh(x@weights[prefix+"channel_weight"].T+weights[prefix+"channel_bias"])
            pooled=np.r_[channel.mean(axis=0),np.float32(phys[i,-1])].astype(np.float32)
            val=float((pooled@weights[prefix+"readout_weight"].T+weights[prefix+"readout_bias"]).item())
            values[s].append(RESIDUAL_CAP*np.tanh(val/RESIDUAL_CAP))
    result={"phys_rank":base}
    for s in SEEDS:result[f"mean_{s}"]=base+np.array(values[s])
    result["mean_mean2"]=(result["mean_104729"]+result["mean_130363"])/2
    return result
