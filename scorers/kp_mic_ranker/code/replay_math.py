"""Frozen numerical routines for family, fold, correction and budget reproduction."""

from collections import Counter

import numpy as np

from scipy.stats import rankdata

from sklearn.model_selection import GroupKFold

def bits(pattern):
    """Bit mask per character of pattern (bit i is set where pattern[i] is that character), for distance()."""
    masks={}
    for i,char in enumerate(pattern):
        masks[char]=masks.get(char,0)|(1<<i)
    return masks

def distance(pattern,query,masks):
    """Levenshtein distance between pattern and query by the bit-parallel method; masks = bits(pattern)."""
    m=len(pattern)
    full=(1<<m)-1
    pv,mv,ed=full,0,m
    top=1<<(m-1)
    for char in query:
        eq=masks.get(char,0)
        xv=eq|mv
        xh=(((eq&pv)+pv)^pv)|eq
        ph=mv|~(xh|pv)
        mh=pv&xh
        ed+=int(bool(ph&top))-int(bool(mh&top))
        ph=((ph<<1)|1)&full
        mh=(mh<<1)&full
        pv=(mh|~(xv|ph))&full
        mv=ph&xv
    return ed

class Union:
    """Union-find over the given keys; the smaller key always becomes the root, so a set is named by its smallest member."""
    def __init__(self,groups):
        self.parent={key:key for key in groups}

    def root(self,x):
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x

    def unite(self,a,b):
        a,b=self.root(a),self.root(b)
        if a!=b:
            self.parent[max(a,b)]=min(a,b)

def norm(x):
    """Rows of x scaled to unit length; a row with norm <= 1e-12 is left unscaled."""
    n=np.linalg.norm(x,axis=1)
    return x/np.where(n>1e-12,n,1.)[:,None]

def percent(x):
    """Midrank percentile (rank - 0.5) / n of every value among x."""
    return (rankdata(x)-.5)/len(x)

def train_part(features,seq_groups,training,scores,active,seed):
    """Fit the family correction on the training rows.

    Per family (in order of first appearance): the median of percentile(activity) - percentile(base score), centred over
    families; per feature view: the weighted centre and spread and one unit-length prototype per family.
    Returns ((views, family errors, family errors shuffled with seed), diagnostics); ValueError below 8 families.
    """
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
    """Family correction of new rows from the output of train_part.

    Similarity to the prototypes is the .3/.3/.3/.1 blend over the four views; the 8 most similar families are weighted by
    exp((s - best s) / .15) / (4 + sum of those weights). Returns (correction, correction from the shuffled errors).
    """
    fitted,y,yr=cache
    if len(views)!=len(fitted) or len(fitted)!=4:raise ValueError("Expected four feature views")
    sim=sum(w*(norm((v-center)/sd)@prototype.T) for v,(center,sd,prototype),w in zip(views,fitted,(.3,.3,.3,.1)))
    nearest=np.argsort(-sim,axis=1,kind='stable')[:,:8]
    val=np.take_along_axis(sim,nearest,axis=1)
    w=np.exp((val-val[:,:1])/.15)
    w/=4+w.sum(axis=1,keepdims=True)
    return (w*y[nearest]).sum(axis=1),(w*yr[nearest]).sum(axis=1)

def _hamilton(total, weights, capacities):
    """Largest-remainder (Hamilton) split of total seats over the folds in proportion to weights, at most capacities each.

    Folds whose proportional share reaches their capacity are filled first and the rest is apportioned again.
    """
    if total < 0 or total > sum(capacities):
        raise ValueError("Budget exceeds distinct eligible units")
    seats = [0] * len(weights)
    active = [i for i, capacity in enumerate(capacities) if capacity > 0]
    remaining = total
    while remaining:
        denom = sum(weights[i] for i in active)
        if not denom:
            raise ValueError("Positive quota without eligible weighted folds")
        fixed = [i for i in active if remaining * weights[i] >= capacities[i] * denom]
        if fixed:
            for i in fixed:
                seats[i] = capacities[i]
            remaining -= sum(seats[i] for i in fixed)
            active = [i for i in active if i not in fixed]
            continue
        for i in active:
            seats[i] = (remaining * weights[i]) // denom
        rest = remaining - sum(seats[i] for i in active)
        by_remainder = sorted(active, key=lambda i: (-(remaining * weights[i] % denom), i))
        for i in by_remainder[:rest]:
            seats[i] += 1
        remaining = 0
    if sum(seats) != total or not all(0 <= s <= c for s,c in zip(seats,capacities)):
        raise ValueError("Hamilton allocation violated its invariants")
    return seats

def group_folds(rows,seed):
    """Fold number 1-5 of every row, by group (the unit column).

    seed None: sklearn GroupKFold; otherwise a seeded shuffle followed by greedy assignment of the largest groups to the
    lightest fold. ValueError if a group or a sequence crosses folds, or (seed None) the window counts changed.
    """
    groups=np.asarray([r['unit'] for r in rows])
    if seed is None:
        folds=np.zeros(len(rows),int)
        for f,(_,ids) in enumerate(GroupKFold(5).split(groups,groups=groups),1):
            folds[ids]=f
    else:
        sizes=Counter(groups); units=sorted(sizes)
        rng=np.random.default_rng(seed); rng.shuffle(units)
        units.sort(key=lambda u:-sizes[u])
        load=[0]*5; assignment={}
        for u in units:
            f=int(np.argmin(load))
            assignment[u]=f+1;load[f]+=sizes[u]
        folds=np.array([assignment[u] for u in groups])
    win=np.array([10<=int(r['len'])<=20 for r in rows])
    seq=np.array([r['seq'] for r in rows])
    for f in range(1,6):
        sel=folds==f
        if set(groups[sel]) & set(groups[~sel]) or set(seq[sel]) & set(seq[~sel]):
            raise ValueError("A group or sequence crosses folds")
    if seed is None and [int(sum(win & (folds==f))) for f in range(1,6)]!=[71,61,67,64,51]:
        raise ValueError("Original fold window counts changed")
    return folds

def relocate(old,comp):
    """Move each family (comp) that spans several folds into one fold: the one holding most of its members,
    ties to the lightest and then the lowest fold. Returns (new folds, families that were split, rows moved)."""
    repaired=old.copy()
    load=np.bincount(old,minlength=6)
    members=[np.flatnonzero(comp==g) for g in set(comp)]
    cross=[v for v in members if len(set(old[v]))>1]
    nmove=0
    for m in sorted(cross,key=lambda x:(-len(x),x[0])):
        counts=np.bincount(old[m],minlength=6);mx=max(counts[1:])
        options=np.flatnonzero(counts==mx);load-=counts
        f=min(options,key=lambda x:(load[x],x))
        repaired[m]=f;load[f]+=len(m);nmove+=len(m)-mx
    if (old!=repaired).sum()!=nmove:raise ValueError("Relocation count mismatch")
    if not all(len(set(repaired[m]))==1 for m in members):raise ValueError("A family still crosses folds after relocation")
    return repaired,len(cross),int(nmove)
