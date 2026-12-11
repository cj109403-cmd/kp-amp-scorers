import numpy as np

VIEWS = ("esmc","pepbert","prott5","phys")
BRANCHES = ("phys_rank","threshold")


def _views(features, phys):
    if isinstance(features,dict):
        features=[features[key] for key in VIEWS[:-1]]
    if len(features)!=3:
        raise ValueError('Expected three embedding matrices')
    matrices=[np.asarray(value,dtype=np.float64) for value in (*features,phys)]
    return [v.reshape(1,-1) if v.ndim==1 else v for v in matrices]

def _score_raw(matrices, weights):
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
