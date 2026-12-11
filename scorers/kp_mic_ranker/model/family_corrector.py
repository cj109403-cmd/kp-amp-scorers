"""CPU-only scoring for the frozen development-family correction. All score inputs must share the same base model."""
from pathlib import Path
import numpy as np

VIEWS=(('esmc',1152),('pepbert',320),('prott5',1024),('phys',28))
WEIGHTS=(.30,.30,.30,.10)
NEIGHBORS=8          # nearest family prototypes that contribute to the correction
TEMPERATURE=.15      # neighbour weights are exp((similarity - best similarity) / TEMPERATURE)
PRIOR_WEIGHT=4       # weight of 'no correction' in the denominator of the neighbour weights
MIN_NORM=1e-12       # a feature row shorter than this is left unscaled
TIE_TOLERANCE=1e-10  # a score this close to a reference anchor counts as tied with it
DEFAULT_MODEL=Path(__file__).resolve().with_name('family_correction.npz')

def load_scorer(path=DEFAULT_MODEL):
    """Load and validate a pickle-free postprocessor. The archive contains no sequences or held-out labels."""
    with np.load(path,allow_pickle=False) as archive:
        state={k:archive[k] for k in archive.files}
    if state['format_version'].shape!=() or int(state['format_version'])!=1:
        raise ValueError('Unsupported family correction format')
    if any(not np.isfinite(x).all() for x in state.values()):
        raise ValueError('Non-finite family correction weights')
    errors=state['family_residual'];ref=state['base_reference']
    if errors.ndim!=1 or len(errors)<NEIGHBORS or ref.ndim!=1 or not len(ref) or np.any(np.diff(ref)<0):
        raise ValueError('Invalid family count or base reference')
    for key,d in VIEWS:
        center,scale,prototypes=(state[key+'_'+k] for k in ('center','scale','prototypes'))
        if center.shape!=(d,) or scale.shape!=(d,) or prototypes.shape!=(len(errors),d) or np.any(scale<=0):
            raise ValueError('Invalid shape or scale for '+key)
    return state

def base_percentile(raw_score,state):
    """Fold-specific midrank with the same tolerance as the existing base scorer's robust_midrank."""
    raw=np.asarray(raw_score,dtype=np.float64)
    if not np.isfinite(raw).all() or raw.ndim>1:raise ValueError('Expected finite scalar or vector of raw base scores')
    ref=state['base_reference']
    return (np.searchsorted(ref,raw-TIE_TOLERANCE,side='left')+np.searchsorted(ref,raw+TIE_TOLERANCE,side='right'))/(2*len(ref))

def score_batch(mean_pct,esmc,pepbert,prott5,phys,state):
    """Return independent family-adjusted activity scores for aligned 10–20-aa free/AMD entities."""
    p=np.asarray(mean_pct,dtype=np.float64)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Expected a nonempty vector of base percentiles in [0,1]')
    sim=np.zeros((len(p),len(state['family_residual'])),dtype=np.float64)
    for (key,d),weight,mat in zip(VIEWS,WEIGHTS,(esmc,pepbert,prott5,phys)):
        x=np.asarray(mat,dtype=np.float64)
        if x.shape!=(len(p),d) or not np.isfinite(x).all():raise ValueError('Bad '+key+' features')
        if key=='phys':
            length=x[:,0]
            if (length<10).any() or (length>20).any() or (length!=np.floor(length)).any() or not np.isin(x[:,-1],(0.,1.)).all():
                raise ValueError('Requires 10–20 residues and C-terminal free=0 or AMD=1')
        z=(x-state[key+'_center'])/state[key+'_scale']
        norm=np.linalg.norm(z,axis=1);z/=np.where(norm>MIN_NORM,norm,1.)[:,None]
        sim+=weight*(z@state[key+'_prototypes'].T)
    neighbors=np.argsort(-sim,axis=1,kind='stable')[:,:NEIGHBORS]
    close=np.take_along_axis(sim,neighbors,axis=1)
    w=np.exp((close-close[:,:1])/TEMPERATURE);w/=PRIOR_WEIGHT+w.sum(axis=1,keepdims=True)
    return p+(w*state['family_residual'][neighbors]).sum(axis=1)

def score_one(mean_pct,esmc,pepbert,prott5,phys,state):
    """Single-entity form of score_batch; each feature block is one flat vector."""
    blocks=[np.asarray(x) for x in (esmc,pepbert,prott5,phys)]
    if np.asarray(mean_pct).shape!=() or any(x.ndim!=1 for x in blocks):
        raise ValueError('Expected one scalar and four one-dimensional feature blocks')
    return float(score_batch([mean_pct],*[x[None,:] for x in blocks],state)[0])
