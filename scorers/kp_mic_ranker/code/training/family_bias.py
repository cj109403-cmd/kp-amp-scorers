import numpy as np
from scipy.stats import rankdata

def norm(x):
    """Rows of x scaled to unit length; a row with norm <= 1e-12 is left unscaled."""
    n=np.linalg.norm(x,axis=1)
    return x/np.where(n>1e-12,n,1.)[:,None]

def percent(x):
    """Midrank percentile (rank - 0.5) / n of every value among x."""
    return (rankdata(x)-.5)/len(x)

def train_part(features,seq_groups,training,scores,active,seed):
    """Same routine as replay_math.train_part (refit_fivefold.py trains with this copy, replay_check.py replays with that one)."""
    # The caller only supplies the eligible training labels and their protected cross-fit scores.
    groups=seq_groups[training]
    uniq,first,which,counts=np.unique(groups,return_index=True,return_inverse=True,return_counts=True)
    family_order=np.argsort(first)
    if len(uniq)<8:raise ValueError("Fewer than 8 training families")
    obs=percent(active)-percent(scores)
    errors=np.array([np.median(obs[which==i]) for i in family_order])
    y=errors-errors.mean()
    y_shuffled=np.random.default_rng(seed).permutation(y)
    weight=1./counts[which];weight/=weight.sum()
    views=[]
    for v in features:
        train=v[training]
        center=weight@train
        sd=np.sqrt(weight@np.square(train-center));sd=np.where(sd>1e-12,sd,1.)
        unit=norm((train-center)/sd)
        prototypes=norm(np.stack([unit[which==i].mean(axis=0) for i in family_order]))
        views.append((center,sd,prototypes))
    return (views,y,y_shuffled),{'families':len(y),'labels':len(training),'family_error_sd':float(np.std(y))}

def predict(cache,views):
    """Same routine as replay_math.predict, except that the number of views is not checked here."""
    fitted,y,yr=cache
    sim=sum(w*(norm((v-center)/sd)@prototype.T) for v,(center,sd,prototype),w in zip(views,fitted,(.3,.3,.3,.1)))
    nearest=np.argsort(-sim,axis=1,kind='stable')[:,:8]
    val=np.take_along_axis(sim,nearest,axis=1)
    w=np.exp((val-val[:,:1])/.15)
    w/=4+w.sum(axis=1,keepdims=True)
    return (w*y[nearest]).sum(axis=1),(w*yr[nearest]).sum(axis=1)
