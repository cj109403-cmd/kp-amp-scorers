import numpy as np


def pattern(seq,form,qc):
    # pH 7.0 sidechain charge and terminal contributions use the same pKas as the initial 28 dimensions.
    q=np.array([(1/(1+10**(7-qc.SIDE_PKA[a]))) if a in 'HKR' else (-1/(1+10**(qc.SIDE_PKA[a]-7))) if a in 'DECY' else 0. for a in seq])
    q[0]+=1/(1+10**(7-qc.N_TERMINAL_PKA))
    if form=='free':q[-1]-=1/(1+10**(qc.C_TERMINAL_PKA-7))
    h=np.array([qc.HYDROPATHY[a] for a in seq])
    features=[]
    for values in (h,q):
        centered=values-values.mean()
        n=len(values)
        for lag in (1,3,4):
            features.append(float(np.mean(centered[lag:]*centered[:-lag])) if n>lag else 0.)
        width=min(4,n)
        rolling=np.convolve(values,np.ones(width)/width,mode='valid')
        features.extend([float(rolling.max()),float(rolling.min()),float(values[:width].mean()),float(values[-width:].mean())])
    features.extend([float(np.mean(q*h)),float(np.mean(np.abs(q)))])
    return features
