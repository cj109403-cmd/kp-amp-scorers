"""Frozen mean residual API: group-cross-fitted teachers, train-only residue PCA, matched CPU scoring."""
import importlib.util
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

CODE=Path(__file__).resolve().parent
SEEDS=(104729,130363)
VIEWS=("esmc","pepbert","prott5","phys")


def helper(name):
    p=CODE/(name+".py")
    if p.resolve()!=p:raise ValueError("Unexpected code alias")
    s=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod);return mod


def make_teacher(rows,emb,phys,tr,va,guard,*,export_teacher=False):
    """Training cross-fitted phys_rank anchors, train labels only, and independent query anchors."""
    guard()
    m=helper("kernels")
    tr=np.asarray(tr,dtype=int);va=np.asarray(va,dtype=int)
    units=np.asarray([r["unit"] for r in rows]);oof=np.full(len(tr),np.nan)
    if set(units[tr])&set(units[va]):raise ValueError("Outer train/query unit overlap")
    def hide(exposed):
        restricted=[dict(unit=r["unit"]) for r in rows]
        for i in exposed:
            for k in ("lo","hi","type","lab16"):restricted[i][k]=rows[i][k]
        return restricted
    for a,b in GroupKFold(3).split(tr,groups=units[tr]):
        guard()
        if set(units[tr[a]])&set(units[tr[b]]):raise ValueError("Inner train/query overlap")
        out,_=m.predict_fold(hide(tr[a]),emb,phys,tr[a],tr[b])
        oof[b]=out["phys_rank"]
    if not np.isfinite(oof).all():raise ValueError("Incomplete teacher cross fit")
    if len(va):base=m.predict_fold(hide(tr),emb,phys,tr,va)[0]["phys_rank"]
    else:base=np.empty(0)
    exact=np.array([rows[i]["type"]=="exact" for i in tr])
    pack=dict(train=tr,valid=va,train_anchor=oof,valid_anchor=base,train_window=np.array([10<=int(rows[i]["len"])<=20 for i in tr]),
              train_exact=exact,train_lo=np.array([float(rows[i]["lo"]) if ex else 0. for i,ex in zip(tr,exact)]),train_groups=units[tr])
    if export_teacher:
        guard()
        ex=helper("export")
        w,_=ex.train_heads(m,hide(tr),emb,phys,tr)
        slim={"phys_rank_intercept":w["phys_rank_intercept"]}
        for key in VIEWS:
            for suf in ("_mean","_scale","_phys_rank_coef"):slim[key+suf]=w[key+suf]
        if len(va):
            direct=teacher_predict([a[va] for a in emb],phys[va],slim)
            np.testing.assert_allclose(direct,base,rtol=0,atol=1e-8)
        return pack,slim
    return pack


def teacher_predict(emb,phys,weights):
    """Same computation as model/mean_ranker.teacher_predict; here it checks an exported teacher against the fitted one."""
    if len(emb)!=3:raise ValueError("Expected ESM-C, PepBERT and ProtT5 views")
    n=len(phys);s=np.full(n,float(weights["phys_rank_intercept"]))
    for key,arr,size in zip(VIEWS,[*emb,phys],[1152,320,1024,28]):
        arr=np.asarray(arr,dtype=np.float64)
        if arr.shape!=(n,size) or not np.isfinite(arr).all():raise ValueError("Invalid "+key+" features")
        s+=((arr-weights[key+"_mean"])/weights[key+"_scale"])@weights[key+"_phys_rank_coef"]
    return s


def pca_transform(raw,idx,lengths,tr):
    """Network input of every residue: 32 PCA scores (randomized PCA fitted on the residues of the training peptides with a
    fixed seed, scaled by the square root of the explained variance) and 4 position features (relative position, its square,
    first-3 and last-3 flags). Returns the (n, longest, 36) float32 input, the residue mask and the PCA arrays."""
    n=len(idx);base=raw[idx];pos=np.arange(raw.shape[1])[None,:];mask=pos<lengths[:,None]
    p=PCA(n_components=32,svd_solver="randomized",n_oversamples=10,iterated_power=3,random_state=20261204).fit(base[tr][mask[tr]])
    denom=np.maximum(np.sqrt(p.explained_variance_),1e-6)
    z=p.transform(base[mask])/denom
    x=np.zeros((n,raw.shape[1],36),dtype=np.float32);x[:,:,:32][mask]=z
    rel=2*pos/np.maximum(lengths[:,None]-1,1)-1
    x[:,:,32]=rel;x[:,:,33]=rel**2;x[:,:,34]=pos<3;x[:,:,35]=pos>=lengths[:,None]-3
    return x,mask,dict(pca_components=p.components_.copy(),pca_mean=p.mean_.copy(),pca_scale=denom.copy())


def fit_head(raw_unique,entity_index,lengths,amidated,pack,device="cpu",guard=lambda:None):
    """Return validation predictions, pickle-free PCA/head arrays, and training diagnostics.

    If pack['valid'] is empty, return fitted training-row scores using optional pack['deployment_anchor']
    strictly for serialisation verification. No training or external accuracy is evaluated here.
    """
    import torch
    from torch import nn
    old=helper("mean_layers")
    guard()
    tr,va=pack["train"],pack["valid"]
    x,mask,pca=pca_transform(raw_unique,entity_index,lengths,tr)
    x=torch.from_numpy(x).to(device);mask=torch.from_numpy(mask).to(device)
    term=torch.from_numpy(np.asarray(amidated,dtype=np.float32)).to(device)
    ex=pack["train_exact"].astype(bool);ti=tr[ex]
    lo=pack["train_lo"][ex];units=pack["train_groups"][ex];win=pack["train_window"][ex].astype(bool)
    edges=(lo[:,None]<lo[None,:])&(units[:,None]!=units[None,:])
    def ids(mat):
        i,j=np.where(mat)
        if not len(i):raise ValueError("No group-separated comparable pairs")
        return torch.from_numpy(i).to(device),torch.from_numpy(j).to(device)
    full=ids(edges);window=ids(edges&win[:,None]&win[None,:])
    base=torch.tensor(pack["train_anchor"][ex],dtype=torch.float32,device=device)
    xx=x[ti];mm=mask[ti];tt=term[ti];pred={};info={};artifact=dict(pca)
    if len(va):query=va;anchor=pack["valid_anchor"]
    else:query=tr;anchor=pack["deployment_anchor"]
    for seed in SEEDS:
        guard()
        if str(device).startswith("cuda"):torch.manual_seed(seed)
        else:torch.default_generator.manual_seed(seed)
        net=old.Head(False).to(device);pars=list(net.parameters())
        opt=torch.optim.AdamW(pars,lr=.002,weight_decay=.02)
        grad=[];losses=[]
        for ep in range(48):
            guard();opt.zero_grad(set_to_none=True)
            d,_,_=net(xx,mm,tt)
            if ep==0 and torch.count_nonzero(d).item()!=0:raise ValueError("Unexpected initial residual")
            score=base+d
            loss=.3*old.rank_loss(score,full)+.7*old.rank_loss(score,window)+.15*d.square().mean()
            loss.backward()
            grad.append(float(nn.utils.clip_grad_norm_(pars,1.).detach()))
            opt.step();losses.append(float(loss.detach()))
        with torch.no_grad():
            delta,_,_=net(x[query],mask[query],term[query])
            vals=delta.cpu().double().numpy()
        if not np.isfinite(vals).all() or not max(grad)>0:raise ValueError("Invalid residual fit")
        pred["mean_"+str(seed)]=anchor+vals
        info[str(seed)]=dict(gradient_max=max(grad),loss_first=losses[0],loss_last=losses[-1],parameters=sum(p.numel() for p in pars))
        for name,v in net.state_dict().items():artifact[f"s{seed}_"+name.replace(".","_")]=v.detach().cpu().numpy().copy()
    pred["mean_mean2"]=np.mean([pred["mean_"+str(s)] for s in SEEDS],axis=0)
    return pred,artifact,info


