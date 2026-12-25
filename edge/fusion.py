"""Frozen normalized, persistence-gated continuous fusion. No GT input."""
import math
POLICIES = {
    'confidence':None, 'motion':None, 'dual':None,
    'w25_t100':(.25,1.0), 'w50_t075':(.50,.75), 'w50_t100':(.50,1.0),
    'w50_t125':(.50,1.25), 'w75_t100':(.75,1.0),
}
WEIGHTED = tuple(k for k,v in POLICIES.items() if v is not None)

def s4_motion_ratio(kalman,bbox,factor,is_anomaly):
    import numpy as np
    cx=(bbox[0]+bbox[2])/2.0; cy=(bbox[1]+bbox[3])/2.0
    dist=np.hypot(cx-kalman.x[0,0],cy-kalman.x[1,0])
    hist=kalman.residual_history
    threshold=max(np.mean(hist)+factor*np.std(hist),30.0) if len(hist)>10 else 30.0
    if bool(dist>threshold)!=bool(is_anomaly): raise RuntimeError('Kalman anomaly audit mismatch')
    ratio=float(dist/threshold)
    if not math.isfinite(ratio): raise RuntimeError('Nonfinite motion ratio')
    return ratio

def s4_weighted_decision(score,motion_ratio,counter,n,score_threshold,weight,tau):
    rc=max(0.0,(1.0-float(score))/(1.0-float(score_threshold)))
    rm=float(motion_ratio) if counter>=n else 0.0
    risk=weight*rc+(1.0-weight)*rm
    if not math.isfinite(risk): raise RuntimeError('Nonfinite fusion risk')
    return rc,rm,risk,bool(risk>tau)

def build_weighted_run(original,path):
    scope=dict(vars(original));scope.update(s4_motion_ratio=s4_motion_ratio,s4_weighted_decision=s4_weighted_decision)
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),scope)
    return scope['run']


# Frozen configuration selected by the 135-point
# development-set oracle experiment.
POLICIES['w60_t010'] = (0.60, 0.10)

if isinstance(WEIGHTED, dict):
    WEIGHTED['w60_t010'] = (0.60, 0.10)
elif isinstance(WEIGHTED, set):
    WEIGHTED.add('w60_t010')
elif isinstance(WEIGHTED, frozenset):
    WEIGHTED = WEIGHTED | {'w60_t010'}
elif isinstance(WEIGHTED, list):
    WEIGHTED.append('w60_t010')
elif isinstance(WEIGHTED, tuple):
    WEIGHTED = WEIGHTED + ('w60_t010',)
else:
    raise RuntimeError('Unknown WEIGHTED structure')
