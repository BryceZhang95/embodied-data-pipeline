"""Register the QC version with the SDK first; run preflight, submit, verify, then export."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import psycopg2
from psycopg2 import sql

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'SDK'))
from datainfra_sdk.config import settings
from datainfra_sdk.definition import Version
from datainfra_sdk.generator import generate
from datainfra_sdk.export_wam import parent_partition,read_selection,render,write_yaml
from export_episodes import query_records, write_records
sys.path.insert(0,str(HERE.parents[1]/"tools/dataset_handoff/quality-control"))
from release_io import batches,FIELDS,KEY
import pyarrow.parquet as pq

def matches(values,conditions):
    # Named training presets are independent checks of scalar equality and IN against local data.
    for field, target in conditions.items():
        if field not in ('effector_type',):
            raise ValueError(f'Unsupported preset field {field}; use the SDK CLI for exploratory SQL/JSONB filters')
        if values[field] not in (target if isinstance(target,list) else [target]):return False
    return True

def registry(conn,dataset,meta):
    local=pq.read_table(meta/'episodes.parquet',columns=list(KEY)).to_pylist()
    keys={(r['lerobot_path'],r['episode_index']) for r in local}
    with conn.cursor() as cur:
        cur.execute('SELECT lerobot_path,in_lerobot_episode_id,episode_uuid,lerobot_uuid FROM public.data WHERE dataset_name=%s',(dataset,))
        rows=cur.fetchall()
        cur.execute('SELECT s.lerobot_uuid,s.register_finish,e.episode_count,e.episodes_uuid_list FROM public.status s LEFT JOIN public.lerobot_episode e USING(lerobot_uuid) WHERE s.dataset_name=%s',(dataset,))
        registered=cur.fetchall()
    ids={(p,i):uid for p,i,uid,robot in rows}
    if not keys or len(keys)!=len(local) or len(rows)!=len(keys) or len(set(ids.values()))!=len(keys) or ids.keys()!=keys:
        raise ValueError('Release and registered episode identities differ')
    members={}
    for _,_,uid,robot in rows:members.setdefault(robot,set()).add(uid)
    for robot,done,n,uuids in registered:
        actual=members.pop(robot,None)
        if not done or n is None or not isinstance(uuids,list) or len(uuids)!=n or actual!=set(uuids) or len(actual)!=n:
            raise ValueError(f'Invalid or incomplete registration: {robot}')
    if members:raise ValueError('Robot missing from status table')
    return ids,len(registered)

def run(a):
    cfg=json.loads(a.config.read_bytes())
    base=a.config.resolve().parent
    meta=base/cfg['metadata'];version=Version.load(base/cfg['manifest'])
    names=[c.name for c in version.columns]
    if {c.name:c.type for c in version.columns}!=dict(is_trainable='boolean',split='text',effector_type='text',exclusion_reasons='jsonb',qc_results='jsonb'):
        raise ValueError('SDK manifest does not define the five QC columns')
    digest={name:hashlib.file_digest((meta/name).open('rb'),'sha256').hexdigest() for name in ('episodes.parquet','checks.parquet')}
    if 'sha256' in cfg and cfg['sha256']!=digest:raise ValueError('Local release fingerprint mismatch')
    with closing(psycopg2.connect(**settings(a.env,a.reader_config,reader=True))) as conn:
        conn.set_session(readonly=True,isolation_level='REPEATABLE READ')
        with conn: ids,robots=registry(conn,cfg['dataset'],meta)
        stats=Counter()
        localsets={name:set() for name in cfg['presets']}
        columns=sql.SQL(',').join(sql.Identifier(version.physical(n)) for n in names)
        readback=sql.SQL('SELECT episode_uuid,{},{} FROM public.data WHERE episode_uuid=ANY(%s::uuid[])').format(sql.SQL('qc_version={} AND is_trainable IS NOT NULL').format(sql.Literal(version.version_no)),columns)
        with conn,conn.cursor() as cur:
            for batch in batches(meta):
                if a.mode=='verify':
                    cur.execute(readback,([ids[k] for k,_ in batch],))
                    got={uid:(ok,dict(zip(names,vals))) for uid,ok,*vals in cur}
                for key,row in batch:
                    if a.mode=='verify' and got.get(ids[key])!=(True,row):
                        raise ValueError(f'Production value mismatch: {key}')
                    stats['episodes']+=1;stats['checks']+=len(row['qc_results'])
                    if row['is_trainable']:
                        stats['eligible']+=1
                        if a.mode=='export':
                            for name,where in cfg['presets'].items():
                                if matches(row,where):localsets[name].add((*key,row['split']))
            if a.mode=='verify':
                cur.execute('SELECT count(*) FROM public.status WHERE dataset_name=%s AND qc_version=%s',(cfg['dataset'],version.version_no))
                if cur.fetchone()[0]!=robots:raise ValueError('Incomplete root markers')
        result=dict(mode=a.mode,environment=a.env,version=version.key,dataset=cfg['dataset'],roots=robots,sha256=digest,**stats)
        if a.mode=='submit':
            with TemporaryDirectory() as tmp:
                pkg=generate(version,Path(tmp));sys.path.insert(0,str(pkg))
                cls=importlib.import_module(pkg.name).Client
                with cls(a.env,config=a.writer_config,reader_config=a.reader_config,pool_size=1) as client:
                    for batch in batches(meta):
                        for i in range(0,len(batch),256):
                            client.submit_many([(ids[k],row) for k,row in batch[i:i+256]])
        if a.mode=='export':
            if a.output is None or a.output.exists():raise ValueError('Choose a new --output directory')
            a.output.parent.mkdir(parents=True,exist_ok=True)
            release=base/cfg['wam_parent'];parent=parent_partition(release)
            result['configs']={}
            with TemporaryDirectory(dir=a.output.parent) as tmp,conn:
                stage=Path(tmp)/'manifests';stage.mkdir()
                for name,where in cfg['presets'].items():
                    if not name or Path(name).name!=name:raise ValueError('Invalid preset filename')
                    selected=read_selection(conn,version,cfg['dataset'],where,parent)
                    live={(root,i,part) for root,d in selected.items() for part,items in d.items() for i in items}
                    if live!=localsets[name]:raise ValueError(f'{name}: DB/local membership or split differs')
                    if a.format == 'json':
                        records = query_records(conn, version, cfg['dataset'], where)
                        exported = {(row['lerobot_path'], eid, part) for part, rows in records.items()
                                    for row in rows for eid in row['episodes']}
                        if exported != live:
                            raise ValueError(f'{name}: exported JSON differs from verified selection')
                        write_records(stage / name, records)
                        result['configs'][name] = {
                            part: {'episodes': sum(len(row['episodes']) for row in rows),
                                   'sha256': hashlib.sha256((stage / name / f'{part}.json').read_bytes()).hexdigest()}
                            for part, rows in records.items()
                        }
                    else:
                        config,counts=render(release,selected);p=stage/(name+'.yaml');write_yaml(p,config)
                        sha=hashlib.sha256(p.read_bytes()).hexdigest()
                        ref=cfg.get('expected_yaml_sha256',{}).get(name)
                        if ref and ref!=sha:raise ValueError(f'{name}: reference YAML differs')
                        result['configs'][name]=dict(**counts,sha256=sha)
                (stage/'receipt.json').write_text(json.dumps(result,indent=2))
                stage.rename(a.output)
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['preflight','submit','verify','export'])
    p.add_argument('config',type=Path);p.add_argument('--env',choices=['test_env','production_env'],default='test_env')
    p.add_argument('--reader-config',type=Path);p.add_argument('--writer-config',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--format', choices=('json', 'yaml'), default='json', help='export format (default: json)')
    print(json.dumps(run(p.parse_args()),indent=2))
