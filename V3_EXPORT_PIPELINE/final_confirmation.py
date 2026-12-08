"""Preregistered paired statistics. This module has no target loader or evaluator CLI."""

import numpy as np


def primary_result(candidate, reference, issue_indices, lead, *, identical_predictions=False):
    """Evaluate one of the 18 primary comparisons from matched whole-map losses."""
    cand, ref, index = map(np.asarray,(candidate,reference,issue_indices))
    if (lead not in (5,10,15,30,60,120) or cand.ndim!=1 or cand.shape!=ref.shape or cand.shape!=index.shape or
            not np.isfinite(cand).all() or not np.isfinite(ref).all() or np.any(cand<0) or np.any(ref<0)):
        raise ValueError("Independent losses violate the preregistered data shape")
    block=max(3,lead//5)
    if len(index)<96 or len(index)//block<4 or not np.all(np.diff(index)==1):
        return dict(status="INCONCLUSIVE",reason="Insufficient consecutive whole-map blocks")
    if identical_predictions and not np.array_equal(cand,ref):
        raise ValueError("Identical predictions must have identical per-issue loss")
    if identical_predictions:
        return dict(status="EQUALITY",skill=0.,lo=0.,hi=0.)
    if ref.sum()<=0:
        return dict(status="INCONCLUSIVE",reason="Reference MSE is zero")
    rng=np.random.default_rng(2023)
    starts=rng.integers(0,len(index)-block+1,size=(9999,(len(index)+block-1)//block))
    draws=(starts[...,None]+np.arange(block)).reshape(len(starts),-1)[:,:len(index)]
    denominator=ref[draws].sum(axis=1)
    if np.any(denominator<=0):
        return dict(status="INCONCLUSIVE",reason="A paired bootstrap reference has zero loss")
    skill=float(1-cand.sum()/ref.sum())
    boot=1-cand[draws].sum(axis=1)/denominator
    if boot.std()<1e-14:
        return dict(status="INCONCLUSIVE",reason="Degenerate non-identical paired loss",skill=skill)
    alpha=.05/18
    low,high=np.quantile(boot,[alpha,1-alpha])
    lo,hi=2*skill-high,2*skill-low
    status="PASS" if lo>-.01 else "FAIL" if hi<-.01 else "INCONCLUSIVE"
    return dict(status=status,skill=skill,lo=float(lo),hi=float(hi))
