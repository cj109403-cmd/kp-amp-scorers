import numpy as np
from sklearn.preprocessing import StandardScaler
VIEWS=('esmc','pepbert','prott5','phys')
BRANCHES=('phys_rank','threshold')

def _views(features, phys):
    """The three embedding matrices (dict or ordered triple) and phys as float64 2-D arrays."""
    if isinstance(features,dict):
        features=[features[key] for key in VIEWS[:-1]]
    if len(features)!=3:
        raise ValueError('Expected three embedding matrices')
    matrices=[np.asarray(value,dtype=np.float64) for value in (*features,phys)]
    return [v.reshape(1,-1) if v.ndim==1 else v for v in matrices]

def _score_raw(matrices, weights):
    """Raw phys_rank and threshold scores: intercept plus the standardised views times their coefficients."""
    n=matrices[0].shape[0]
    scores={key:np.full(n,float(weights[key+'_intercept'])) for key in BRANCHES}
    for name,m in zip(VIEWS,matrices):
        mu,sd=weights[name+'_mean'],weights[name+'_scale']
        if m.shape!=(n,len(mu)) or not np.isfinite(m).all():
            raise ValueError('Expected finite aligned inputs for '+name)
        z=(m-mu)/sd
        for key in BRANCHES:
            scores[key]+=z@weights[name+'_'+key+'_coef']
    return scores

def _percentile(ref,values):
    """Midrank percentile of values in the sorted reference, without a tie tolerance."""
    left=np.searchsorted(ref,values,'left')
    right=np.searchsorted(ref,values,'right')
    return (left+right)/(2*len(ref))

def predict(features,phys,weights):
    """Score one or more A-setting inputs with cached, aligned feature matrices.

    features: dict with esmc, pepbert, prott5 arrays, or that ordered triple.
    phys: 28 columns in the PHYS_NAMES order documented in the JSON.
    weights: np.load('internal_cpu_scorer.npz', allow_pickle=False), or mapping.
    All columns increase toward greater activity. dual is a score, not a probability.
    """
    scores=_score_raw(_views(features,phys),weights)
    scores['rank_cdf']=_percentile(weights['phys_rank_reference'],scores['phys_rank'])
    scores['threshold_cdf']=_percentile(weights['threshold_reference'],scores['threshold'])
    scores['dual']=(scores['rank_cdf']+scores['threshold_cdf'])/2
    return scores

def train_heads(models,rows,features,phys,train):
    """Fit both kernel heads on the rows in train and return them as linear weights over the standardised views.

    models is the training/kernels.py module. Returns (weights, recipe): weights holds the keys predict() reads,
    recipe the counts and chosen penalties.
    """
    matrices=_views(features,phys)
    emb=matrices[:3]
    lo,hi,exact,lab=models._numeric_rows(rows,train)
    unit=np.array([r['unit'] for r in rows])
    chosen,grid,inner=models._choose(emb,matrices[-1],lo,hi,exact,unit,train)
    is_exact=exact[train]
    is_known=lab[train]>=0
    ex=train[is_exact]
    known=train[is_known]
    ix=np.flatnonzero(is_exact)
    iy=np.flatnonzero(is_known)
    # A kernel head is affine in cross-kernel coordinates. Identity and zero
    # expose its coefficients and origin without copying numerical solver code.
    (_, _),(k,_)=models._kernels(emb,matrices[-1],ex,train,train)
    query_x=np.vstack((np.eye(len(ex)),np.zeros(len(ex))))
    values,n_pairs=models._rank(k[np.ix_(ix,ix)],query_x,lo[ex],hi[ex],exact[ex],[chosen['phys_rank']])
    rank_origin=float(values[-1,0])
    dual_rank=values[:-1,0]-rank_origin
    query_y=np.vstack((np.eye(len(known)),np.zeros(len(known))))
    values=models._binary(k[np.ix_(iy,iy)],query_y,lab[known])
    bin_origin=float(values[-1])
    dual_binary=values[:-1]-bin_origin
    weights={'phys_rank_intercept':np.array(rank_origin),'threshold_intercept':np.array(bin_origin)}
    for j,(name,m) in enumerate(zip(VIEWS,matrices)):
        scale=StandardScaler().fit(m[ex])
        fraction=models.PHYS_WEIGHT if name=='phys' else (1-models.PHYS_WEIGHT)/3
        factor=fraction/m.shape[1]
        weights[name+'_mean']=scale.mean_.copy()
        weights[name+'_scale']=scale.scale_.copy()
        weights[name+'_phys_rank_coef']=factor*(scale.transform(m[ex]).T@dual_rank)
        weights[name+'_threshold_coef']=factor*(scale.transform(m[known]).T@dual_binary)
    train_matrices=[m[train] for m in matrices]
    raw=_score_raw(train_matrices,weights)
    for key in BRANCHES:
        weights[key+'_reference']=np.sort(raw[key])
    recipe=dict(n_fit=len(train),n_exact=len(ex),n_known=len(known),unknown_n=len(train)-len(known),
                n_train_units=len(set(unit[train])),n_exact_pairs=n_pairs,
                rank_lambda=chosen['phys_rank'],threshold_lambda=models.BINARY_PENALTY,
                rank_grid_rho=grid['phys_rank'],inner_folds=inner)
    return weights,recipe
