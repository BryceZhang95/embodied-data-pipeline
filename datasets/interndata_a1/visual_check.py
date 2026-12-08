"""One simultaneous RGB frame per source view from the middle episode of a real task."""
import json,subprocess
from pathlib import Path
import pyarrow.parquet as pq
root=Path('/mnt/sfs/public/datasets/interndata-a1')
out=root/'control/camera-samples'
out.mkdir(exist_ok=True)
for robot in ('franka','lift2','split_aloha','genie1'):
    if (out/(robot+'.json')).exists():continue
    marker=next((root/'unpacked').glob('*/'+robot+'/*/EXTRACTED.json'),None)
    if marker is None:continue
    src=marker.parent/json.loads(marker.read_bytes())['roots'][0]
    info=json.loads((src/'meta/info.json').read_bytes())
    parts=[r for f in sorted((src/'meta/episodes').rglob('*.parquet')) for r in pq.read_table(f,columns=[c for c in pq.ParquetFile(f).schema_arrow.names if not c.startswith('stats/')]).to_pylist()]
    row=parts[len(parts)//2];pos=row['length']//2
    roles=[c for c,p in info['features'].items() if p['dtype']=='video']
    for role in roles:
        prefix='videos/'+role+'/'
        video=src/info['video_path'].format(video_key=role,chunk_index=row[prefix+'chunk_index'],file_index=row[prefix+'file_index'])
        sec=row[prefix+'from_timestamp']+pos/info['fps']
        subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-y','-ss',str(sec),'-i',str(video),'-frames:v','1','-vf','scale=260:-2',str(out/(robot+'-'+role+'.jpg'))],check=True)
    (out/(robot+'.json')).write_text(json.dumps(dict(unit=src.name,episode=row['episode_index'],frame=pos,cameras=roles)))
