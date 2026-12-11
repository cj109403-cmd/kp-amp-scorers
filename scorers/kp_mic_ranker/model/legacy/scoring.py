"""CPU-only prediction on supplied cached mean embeddings. No study tables are opened."""
from collections import Counter
import csv,hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
CODE=Path(__file__).resolve().parent
BUNDLE=CODE
QC_PATH=Path(__file__).resolve().parents[2]/'code'/'synth_qc.py'
NAMES=('esmc','pepbert','prott5')
DIMS=(1152,320,1024)
AA='ACDEFGHIKLMNPQRSTVWY'
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    item=importlib.util.module_from_spec(spec);spec.loader.exec_module(item);return item
def verified(path,digest):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Checksum mismatch for '+path.name)
def aligned_features(sequences,keys,features):
    keys=list(keys);look={};duplicates=[]
    for i,s in enumerate(keys):
        if not isinstance(s,str) or not s:raise ValueError('Expected nonempty sequence key')
        if s in look:duplicates.append((i,look[s]))
        else:look[s]=i
    missing=sum(s not in look for s in sequences)
    if missing:raise ValueError(f'Missing cached vectors for {missing} requested entity rows')
    output=[];idx=np.array([look[s] for s in sequences],dtype=int)
    for name,dim in zip(NAMES,DIMS):
        if name not in features:raise ValueError('Missing cached feature: '+name)
        x=np.asarray(features[name],dtype=float)
        if x.shape!=(len(keys),dim) or not np.isfinite(x).all():raise ValueError('Invalid cached feature matrix: '+name)
        if any(not np.array_equal(x[i],x[j]) for i,j in duplicates):
            raise ValueError('Conflicting vectors for the same cached sequence in '+name)
        output.append(x[idx])
    return output
def robust_midrank(reference, scores):
    """Treat a training anchor and its floating-point representation as a tie."""
    absolute_tolerance = 1e-10
    left = np.searchsorted(reference, scores - absolute_tolerance, side='left')
    right = np.searchsorted(reference, scores + absolute_tolerance, side='right')
    return (left + right) / (2 * len(reference))

def equal_weight_rank(scores, weights):
    continuous = robust_midrank(weights['phys_rank_reference'], scores['phys_rank'])
    threshold = robust_midrank(weights['threshold_reference'], scores['threshold'])
    return (continuous + threshold) / 2

class MICScorer:
    def __init__(self,bundle=BUNDLE):
        bundle=Path(bundle)
        config=json.loads((bundle/'bundle_manifest.json').read_text(encoding='utf8'))
        if config['schema']!='kp_mic_internal_v2':raise ValueError('Unknown scorer schema')
        for name in ('base_heads.npz','continuous_heads.npz','hit_head.npz'):verified(bundle/name,config['weights_sha256'][name])
        verified(QC_PATH,config['qc_sha256'])
        for filename in ('chem_pattern.py','hit_ranker.py','base_export.py'):
            verified(CODE/filename,config['source_sha256'][filename])
        self.qc=module(QC_PATH,'internal_synth_qc')
        self.pattern=module(CODE/'chem_pattern.py','internal_pattern').pattern
        self.base_module=module(CODE/'base_export.py','internal_base')
        self.hit=module(CODE/'hit_ranker.py','internal_hit').HitRanker.load(bundle/'hit_head.npz')
        with np.load(bundle/'continuous_heads.npz',allow_pickle=False) as f:self.cont={k:f[k] for k in f.files}
        with np.load(bundle/'base_heads.npz',allow_pickle=False) as f:self.base={k:f[k] for k in f.files}
    def score(self,records,feature_sequences,features):
        """records: dictionaries with seq and form. feature_sequences indexes each input matrix row."""
        records=list(records)
        if not records:return []
        seqs=[r['seq'] for r in records];labels=[r['form'] for r in records];phys=[];aug=[];qcinfo=[]
        for s,t in zip(seqs,labels):
            v=self.qc.assess_peptide(s,t)
            if not v['sequence_valid'] or not v['c_term_valid']:raise ValueError('Invalid peptide sequence or terminal form')
            n=len(s);counts=Counter(s);m=v['metrics']
            descriptors=[n,math.log(n),*[counts[a]/n for a in AA],m['charge_ph7'],m['charge_ph7']/n,
                -m['mean_hydropathy'],m['hydrophobic_moment_100'],m['hydrophobic_fraction'],float(t=='AMD')]
            phys.append(descriptors);aug.append(descriptors+self.pattern(s,t,self.qc));qcinfo.append(v)
        raw=aligned_features(seqs,feature_sequences,features);phys=np.asarray(phys);aug=np.asarray(aug)
        base=self.base_module.predict(raw,phys,self.base);w=self.cont
        dual=equal_weight_rank(base,self.base)
        cscore=np.full(len(records),float(w['chem_intercept']));proper=np.full(len(records),float(w['proper_intercept']))
        for name,x in zip((*NAMES,'phys'),[*raw,phys]):
            for kind,target in [('chem',cscore),('proper',proper)]:
                target+=((x-w[name+'_'+kind+'_mean'])/w[name+'_'+kind+'_scale'])@w[name+'_'+kind+'_coef']
        rz=(aug-w['radial_center'])/w['radial_scale']
        cscore+=np.exp(-cdist(rz,w['radial_references'],'sqeuclidean')/w['radial_width'])@w['radial_coef']
        mu=w['numeric_intercept']-w['numeric_slope']*base['phys_rank'];hit=self.hit.score(raw,phys)
        output=[]
        for i,rec in enumerate(records):
            v=qcinfo[i];inwin=v['in_window'];p=float(proper[i]);m=float(mu[i])
            out={'seq':seqs[i],'form':labels[i],'length_aa':len(seqs[i]),'in_window_10_20':inwin,
                 'activity_rank':float(base['phys_rank'][i]),'activity_rank_chemical_exploratory':float(cscore[i]),
                 'hit16_rank_percentile':float(hit[i]) if inwin else None,'fixed_dual_rank':float(dual[i]) if inwin else None,
                 'mic_log10_uM':m if inwin else None,'mic_uM':_as_uM(m) if inwin else None,
                 'interval_center_log10_uM':p if inwin else None,'synth_review_flags':[flag['code'] for flag in v['flags']]}
            if 'id' in rec:out['id']=rec['id']
            for level in ('80','90'):
                q=float(w['radius'+level])
                out['mic_family_interval'+level+'_uM']=[_as_uM(p-q),_as_uM(p+q)] if inwin else None
            output.append(out)
        return output
def _as_uM(value):
    if not math.isfinite(value) or value>math.log10(np.finfo(float).max) or value<math.log10(np.nextafter(0.,1.)):
        raise ValueError('Predicted concentration outside representable positive range')
    return 10.0**value
