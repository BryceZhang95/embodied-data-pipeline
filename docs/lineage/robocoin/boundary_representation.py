"""Recognize ONLY the boundary-zero convention of the RoboCOIN converter."""
import numpy as np

def dimension_mask(state_mask, action_mask, lo, hi):
    """Recover episode-wide action dimensions; never extend the allowed action interval."""
    sm, am = np.asarray(state_mask), np.asarray(action_mask)
    if sm.shape != am.shape or sm.ndim != 2 or sm.shape[1] != 55 or not 0 <= lo < hi-1 < len(sm):
        raise ValueError('Invalid 55D columns or window')
    dimensions = am[lo]
    if not dimensions.any() or not np.isin(dimensions,[0,1]).all() or not np.all(sm == dimensions):
        raise ValueError('State and active action dimensions are not independently consistent')
    # The legacy converter cleared the transition across each of these boundaries.
    expected = np.broadcast_to(dimensions, am.shape).copy()
    boundaries = sorted({i for i in (lo-1, hi-1, len(am)-1) if i >= 0})
    expected[boundaries] = 0
    if not np.array_equal(am, expected):
        raise ValueError('Frame pattern differs from the documented boundary-zero convention')
    return dimensions.copy(), boundaries
