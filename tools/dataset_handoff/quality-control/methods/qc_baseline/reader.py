"""Read numeric columns only, one Parquet row group at a time."""
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS=['episode_index','frame_index','state_unified','action_unified','mask_state','mask_action',
         'timestamp','source_timestamp','source_dt','mask_source_dt','qc_sample_valid']

def array(column):
    if pa.types.is_fixed_size_list(column.type) or pa.types.is_list(column.type):
        return np.asarray(column.to_pylist())
    return column.to_numpy(zero_copy_only=False)

def metadata(root):
    root=Path(root);info=json.loads((root/'meta/info.json').read_text())
    fs=sorted((root/'meta/episodes').glob('**/*.parquet'))
    if not fs:raise ValueError('No LeRobot v3 episode index')
    rows=[]
    for f in fs:rows.extend(pq.read_table(f).to_pylist())
    ids=[int(e['episode_index']) for e in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate episode_index in metadata')
    return info,sorted(rows,key=lambda e:e['episode_index'])

def read_episodes(root, rows, timestamp_column=None, config=None):
    for episode, table in read_episode_tables(root, rows, timestamp_column, config):
        yield episode, None if table is None else {key: array(table[key]) for key in table.column_names}


def read_episode_tables(root, rows, timestamp_column=None, config=None):
    root=Path(root);wanted={int(e['episode_index']):e for e in rows}
    if not wanted:return
    # Include all existing data files: an episode may continue across files.
    info=json.loads((root/"meta/info.json").read_text()) if (root/"meta/info.json").exists() else {}
    raw_columns=[]
    first, last = min(wanted), max(wanted)
    chunks=[];current=None;yielded=set()
    for path in sorted((root/'data').glob('**/*.parquet')):
        pf=pq.ParquetFile(path)
        names=[c for c in COLUMNS+raw_columns+[timestamp_column] if c and c in pf.schema_arrow.names]
        names=list(dict.fromkeys(names))
        if 'episode_index' not in names:raise ValueError('Missing episode_index: '+str(path))
        # Statistics column index differs for list fields; find physical leaf instead.
        ei=next(i for i in range(pf.metadata.num_columns) if pf.metadata.row_group(0).column(i).path_in_schema=='episode_index') if pf.metadata.num_row_groups else 0
        for rg in range(pf.num_row_groups):
            st=pf.metadata.row_group(rg).column(ei).statistics
            if st and st.has_min_max and (st.max < first or st.min > last):continue
            table=pf.read_row_group(rg,columns=names,use_threads=False)
            ep=array(table['episode_index']);cuts=np.r_[0,np.flatnonzero(np.diff(ep)!=0)+1,len(ep)]
            for a,b in zip(cuts[:-1],cuts[1:]):
                num=int(ep[a])
                if current is not None and num!=current:
                    yield wanted[current], pa.concat_tables(chunks)
                    yielded.add(current);chunks=[];current=None
                if num in wanted:
                    if num in yielded:raise ValueError('Episode rows are noncontiguous: '+str(num))
                    current=num;chunks.append(table.slice(int(a),int(b-a)))
    if current is not None:
        yield wanted[current], pa.concat_tables(chunks)
        yielded.add(current)
    for num in sorted(set(wanted)-yielded):yield wanted[num],None
