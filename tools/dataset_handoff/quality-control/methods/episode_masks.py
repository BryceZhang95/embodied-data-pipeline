"""Check each published 55D mask across the full episode, including trimmed frames."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MASKS = ('mask_state', 'mask_action')
REASON = 'episode_mask_not_constant'

def check_episode_masks(state_mask, action_mask):
    result = {'ok': True, 'frames': len(state_mask)}
    for name, values in zip(MASKS, (state_mask, action_mask)):
        x = np.asarray(values)
        if x.shape != (result['frames'], 55) or not len(x):
            raise ValueError(f'{name}: expected a nonempty (frames, 55) matrix')
        invalid = ~((x == 0) | (x == 1))
        changes = x[1:] != x[:-1]
        at = np.flatnonzero(changes.any(axis=1))
        detail = {'transitions': int(at.size), 'nonbinary_frames': int(invalid.any(axis=1).sum())}
        if len(at):
            detail['change_frames'] = (at + 1).tolist()
            detail['changed_slots'] = np.flatnonzero(changes.any(axis=0)).tolist()
        if invalid.any():
            detail['first_nonbinary_frame'] = int(np.flatnonzero(invalid.any(axis=1))[0])
        result[name] = detail
        result['ok'] &= not (detail['transitions'] or detail['nonbinary_frames'])
    return result

def matrix(column):
    if pa.types.is_fixed_size_list(column.type) and column.type.list_size == 55:
        # values includes the backing buffer of a sliced Arrow array; apply its offset.
        values = column.values.slice(column.offset * 55, len(column) * 55)
        x = values.to_numpy(zero_copy_only=False).reshape(-1, 55)
        if column.null_count:
            x = x.astype(float, copy=True)
            x[column.is_null().to_numpy(zero_copy_only=False)] = np.nan
        return x
    rows = [([np.nan] * 55 if row is None else row) for row in column.to_pylist()]
    return np.asarray(rows, dtype=np.float64)


def scan_root(root, *, windows=None):
    """Carry an episode across batches and shards. Verify row coverage against v3 metadata."""
    root = Path(root)
    lengths = {}
    for path in sorted((root/'meta/episodes').rglob('*.parquet')):
        table = pq.read_table(path, columns=['episode_index', 'length'])
        for eid, n in zip(table['episode_index'].to_pylist(), table['length'].to_pylist()):
            if eid in lengths:
                raise ValueError(f'{root}: duplicate metadata for {eid}')
            lengths[eid] = n
    if not lengths:
        raise ValueError(f'{root}: no v3 episode metadata')
    scanned = {}
    chunks = []
    current = None

    def finish():
        frame, state, action = [np.concatenate(parts) for parts in zip(*chunks)]
        if current in scanned or current not in lengths or not np.array_equal(frame, np.arange(lengths[current])):
            raise ValueError(f'{root}: missing, repeated, or unordered frames for episode {current}')
        scanned[current] = check_episode_masks(state, action)
        if windows and current in windows:
            lo,hi=windows[current]
            if not 0<=lo<hi-1<len(state):
                raise ValueError(f"Invalid mask window {current}: {lo},{hi}")
            scanned[current]=dict(check_episode_masks(state[lo:hi],action[lo:hi]),full_episode=scanned[current])
        chunks.clear()

    for path in sorted((root/'data').rglob('*.parquet')):
        with pq.ParquetFile(path) as pf:
            for b in pf.iter_batches(batch_size=8192, columns=['episode_index','frame_index',*MASKS], use_threads=False):
                if not b.num_rows:
                    continue
                ids = b.column(0).to_numpy()
                fs = b.column(1).to_numpy()
                state, action = (matrix(b.column(i)) for i in (2, 3))
                cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
                for a, z in zip(cuts[:-1], cuts[1:]):
                    eid = int(ids[a])
                    if current is not None and current != eid:
                        finish()
                    current = eid
                    chunks.append((fs[a:z],state[a:z],action[a:z]))
    if chunks:
        finish()
    if set(scanned) != set(lengths):
        raise ValueError(f'{root}: episode coverage differs from v3 metadata')
    return scanned

def apply_gate(episode, integrity, evidence):
    """Record the measured masks and quarantine a failing episode without promoting any prior rejection."""
    integrity['result']['episode_masks'] = evidence
    if not evidence['ok']:
        if REASON not in episode['exclusion_reasons']:
            episode['exclusion_reasons'].append(REASON)
        episode['is_trainable'] = False
        episode['split'] = None
        integrity['status'] = 'failed_episode_masks'
