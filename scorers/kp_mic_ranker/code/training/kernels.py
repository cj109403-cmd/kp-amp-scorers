"""Train-only kernel heads for nested grouped evaluation. Scores increase with activity."""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


PENALTIES = (0.001, 0.01, 0.1, 1.0)
PHYS_WEIGHT = 0.10
BINARY_PENALTY = 0.01


def _kernels(emb, phys, scale_ids, basis_ids, query_ids):
    """Fit scale on scale_ids only. Evaluate cross-kernels against the chosen basis."""
    k = np.zeros((len(basis_ids), len(basis_ids)))
    kv = np.zeros((len(query_ids), len(basis_ids)))
    for matrix in emb:
        scaler = StandardScaler().fit(matrix[scale_ids])
        a = scaler.transform(matrix[basis_ids])
        b = scaler.transform(matrix[query_ids])
        factor = 1.0 / (3 * matrix.shape[1])
        k += (a @ a.T) * factor
        kv += (b @ a.T) * factor
    sc = StandardScaler().fit(phys[scale_ids])
    a = sc.transform(phys[basis_ids])
    b = sc.transform(phys[query_ids])
    kp = (a @ a.T) / phys.shape[1]
    kvp = (b @ a.T) / phys.shape[1]
    return (k, kv), ((1-PHYS_WEIGHT)*k + PHYS_WEIGHT*kp, (1-PHYS_WEIGHT)*kv + PHYS_WEIGHT*kvp)


def _rank(k, kv, lo, hi, ex, penalties):
    """Squared pair differences, normalized by number of strictly ordered pairs."""
    edges = hi[:, None] < lo[None, :]
    n = int(edges.sum())
    if not n:
        raise ValueError("No certain MIC comparisons in the training partition")
    out, inc = edges.sum(axis=1), edges.sum(axis=0)
    lap = -edges.astype(float)
    lap -= edges.T
    np.fill_diagonal(lap, inc + out)
    ev, vec = eigh(k, check_finite=False)
    tol = np.finfo(float).eps * len(lo) * max(1., ev[-1])
    if ev[0] < -32 * tol:
        raise ArithmeticError("Kernel is not positive semidefinite")
    use = ev > tol
    if not use.any():
        raise ArithmeticError("Empty kernel feature space")
    roots = np.sqrt(ev[use])
    vec = vec[:, use]
    phi = vec * roots
    query = (kv @ vec) / roots
    normal = phi.T @ (lap @ phi) / n
    vals, directions = eigh((normal + normal.T)*0.5, check_finite=False)
    rhs = directions.T @ (phi.T @ (inc - out) / n)
    coef = directions @ (rhs[:, None] / (np.maximum(vals, 0.0)[:, None] + np.array(penalties)))
    observed = phi[ex] @ coef
    center, sd = observed.mean(axis=0), observed.std(axis=0, ddof=0)
    if not np.all(sd > np.finfo(float).tiny):
        raise ArithmeticError("Flat rank calibration")
    # Flip the incumbent's MIC direction at the output. Higher values mean more active.
    return -(query @ coef-center) / sd, n


def _binary(k, kv, labels):
    """Binary kernel ridge with unpenalized intercept, fixed mean-loss penalty."""
    y = np.asarray(labels, dtype=float)
    if not np.array_equal(np.unique(y), [0., 1.]):
        raise ValueError("Threshold training needs determined positive and negative labels")
    km = k.mean(axis=0)
    kc = k - km[:, None] - km[None, :] + km.mean()
    kvc = kv - kv.mean(axis=1, keepdims=True) - km[None, :] + km.mean()
    alpha = np.linalg.solve(kc + len(y)*BINARY_PENALTY*np.eye(len(y)), y-y.mean())
    return y.mean() + kvc @ alpha


def _ecdf(reference, scores):
    """Training ECDF using the midpoint of a tied block, with 0 and 1 tails."""
    a = np.sort(reference)
    return (np.searchsorted(a, scores, side='left') + np.searchsorted(a, scores, side='right'))/(2*len(a))


def _choose(emb, phys, lo, hi, exact, unit, train):
    """Inner 3-fold grouped cross-validation on the training rows: for each kernel (incumbent, phys_rank) the penalty with
    the best out-of-fold Spearman. Returns (chosen penalty per kernel, Spearman grid, per-fold diagnostics)."""
    pred = np.full((len(train), len(PENALTIES), 2), np.nan)
    diagnostic = []
    for f,(t,v) in enumerate(GroupKFold(3).split(train, groups=unit[train]), 1):
        tr,va = train[t],train[v]
        if set(unit[tr]) & set(unit[va]):raise ValueError("A group crosses the inner folds")
        fit = tr[exact[tr]]
        kernels = _kernels(emb,phys,fit,fit,va)
        for j,(k,kv) in enumerate(kernels):
            values,n_pairs = _rank(k,kv,lo[fit],hi[fit],exact[fit],PENALTIES)
            pred[v,:,j] = values
        diagnostic.append(dict(fold=f, train_exact=len(fit), train_units=len(np.unique(unit[tr])),
                               valid_exact=int(exact[va].sum()), n_pairs=n_pairs))
    if not np.isfinite(pred).all():
        raise ArithmeticError("Incomplete inner out-of-fold rankings")
    ex = exact[train]
    chosen, grid = {}, {}
    for j,name in enumerate(('incumbent','phys_rank')):
        rho = [float(spearmanr(lo[train][ex], -pred[ex, col, j]).statistic) for col in range(len(PENALTIES))]
        if not np.isfinite(rho).all():
            raise ArithmeticError("Inner validation Spearman undefined")
        best = max(range(len(PENALTIES)), key=lambda col:(rho[col], PENALTIES[col]))
        chosen[name] = PENALTIES[best]
        grid[name] = dict(zip(map(str,PENALTIES),rho))
    return chosen, grid, diagnostic


def _numeric_rows(rows, train):
    """Read labels only for the current outer training indices, never for the query."""
    n = len(rows)
    lo = np.full(n,np.nan)
    hi = np.full(n,np.nan)
    exact = np.zeros(n,dtype=bool)
    label16 = np.full(n,-1,dtype=int)
    for i in train:
        rec = rows[i]
        lo[i],hi[i] = float(rec['lo']),float(rec['hi'])
        exact[i] = rec['type']=='exact'
        label16[i] = int(rec['lab16'])
    if (np.isnan(lo[train]) | np.isnan(hi[train]) | (lo[train] > hi[train])).any():
        raise ValueError("Invalid training bounds")
    if not np.array_equal(lo[exact],hi[exact]) or not np.isfinite(lo[exact]).all():
        raise ValueError("Invalid training exact MIC")
    if not np.isin(label16[train],[-1,0,1]).all():
        raise ValueError("Invalid threshold labels")
    return lo,hi,exact,label16


def predict_fold(rows,embeddings,phys,train,valid):
    """Return (score vectors keyed by head, diagnostics), in valid row order.

    Supply ESM-C, PepBERT and ProtT5 in that order as three aligned matrices,
    or pass a dictionary keyed by esmc/pepbert/prott5. phys is aligned n x 28.
    Fusions average the train-referenced empirical percentiles of both heads.
    Any unresolved threshold labels are excluded from binary fits only.
    """
    if isinstance(embeddings,dict):
        embeddings = [embeddings[k] for k in ('esmc','pepbert','prott5')]
    emb = [np.asarray(m,dtype=np.float64) for m in embeddings]
    phys = np.asarray(phys,dtype=np.float64)
    train,valid = np.asarray(train,dtype=np.intp),np.asarray(valid,dtype=np.intp)
    if (not len(valid) or len(np.unique(train))!=len(train) or len(np.unique(valid))!=len(valid)
        or np.intersect1d(train,valid).size or min(train.min(),valid.min())<0
        or max(train.max(),valid.max())>=len(rows)):
        raise ValueError("Invalid or overlapping outer rows")
    if len(emb)!=3 or phys.shape!=(len(rows),28) or any(m.ndim!=2 or len(m)!=len(rows) for m in emb):
        raise ValueError("Misaligned feature matrices")
    lo,hi,exact,lab = _numeric_rows(rows,train)
    # Group metadata are available per row, but inner validation splits use train only.
    unit = np.array([r['unit'] for r in rows])
    chosen,grid,inner = _choose(emb,phys,lo,hi,exact,unit,train)
    ex = train[exact[train]]
    query = np.r_[train,valid]
    kt,kvt = _kernels(emb,phys,ex,train,query)
    ix = np.flatnonzero(exact[train])
    score = {}
    for name,(k,kv) in zip(('incumbent','phys_rank'),(kt,kvt)):
        v,n_pairs=_rank(k[np.ix_(ix,ix)],kv[:,ix],lo[ex],hi[ex],exact[ex],[chosen[name]])
        score[name]=v[:,0]
    k,kv=kvt
    for name,use in [('threshold',np.flatnonzero(lab[train]>=0)),('exact_threshold',np.flatnonzero((lab[train]>=0)&exact[train]))]:
        score[name]=_binary(k[np.ix_(use,use)],kv[:,use],lab[train[use]])
    bounds,n_bounds = _rank(k,kv,lo[train],hi[train],exact[train],[chosen['phys_rank']])
    score['bounds_rank']=bounds[:,0]
    nfit = len(train)
    result = {name:values[nfit:] for name,values in score.items()}
    for out,name in [('rank_cdf','phys_rank'),('threshold_cdf','threshold'),('exact_threshold_cdf','exact_threshold'),('bounds_rank_cdf','bounds_rank')]:
        result[out]=_ecdf(score[name][:nfit],score[name][nfit:])
    result['dual']=(result['rank_cdf']+result['threshold_cdf'])/2
    result['dual_exact_threshold']=(result['rank_cdf']+result['exact_threshold_cdf'])/2
    result['dual_bounds']=(result['bounds_rank_cdf']+result['threshold_cdf'])/2
    if not all(v.shape==(len(valid),) and np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("Incomplete outer score output")
    diag=dict(n_train=nfit,n_valid=len(valid),n_train_exact=len(ex),n_train_ordered_pairs=n_pairs,
              n_train_bounds_pairs=n_bounds,n_train_threshold=int((lab[train]>=0).sum()),
              n_train_exact_threshold=int(((lab[train]>=0)&exact[train]).sum()),
              n_train_unknown_threshold=int((lab[train]<0).sum()), selected_lambda=chosen,
              inner_grid_spearman=grid,inner_folds=inner,phys_kernel_weight=PHYS_WEIGHT,
              binary_penalty=BINARY_PENALTY,percentile_reference='all outer-training entities',
              score_direction='higher is more active')
    return result,diag


