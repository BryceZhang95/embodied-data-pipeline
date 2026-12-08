"""Produce the same offline QC funnel, coverage and evidence format for each release."""
import argparse
from collections import Counter
from functools import lru_cache
from html import escape
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from release_io import batches,CHECKS
from trace_chart import chart

LABELS=dict(zip(CHECKS,("文件、视频与帧对齐","相机角色与可见性","首尾裁剪与有效窗口","腕部位置与旋转","动作来源与跟随性","运动峰值与平滑度","末端执行器","子任务标注")))
def table(headers, rows):
    head=''.join('<th>'+escape(str(v))+'</th>' for v in headers)
    body=''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)
    return '<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>'

@lru_cache(None)
def root_fps(root):
    p=Path(root)/'meta/info.json'
    return json.loads(p.read_bytes()).get('fps') if p.is_file() else None

def summarize(meta,cfg):
    n=kept=timed=trimmed=0; hours=0.;reasons=Counter();tools=Counter();splits=Counter()
    repairs=Counter();scores=Counter();coverage={k:Counter() for k in CHECKS}
    for batch in batches(meta):
        for (root,ep),row in batch:
            n+=1; c=row['qc_results']
            for k,v in c.items(): coverage[k][v['status']]+=1
            if not row['is_trainable']:
                reasons[row['exclusion_reasons'][0]]+=1
                continue
            kept+=1;tools[row['effector_type']]+=1;splits[row['split']]+=1
            w=c['window']['result']; bounds=w.get('training_window')
            if bounds:
                lo,hi=bounds;length=w['original_frames']
                if not 0<=lo<hi<=length: raise ValueError(f'Bad training window {root}/{ep}')
                trimmed+=int(lo>0 or hi<length)
                rate=w.get('fps') or root_fps(root)
                if rate and math.isfinite(rate) and rate>0:
                    timed+=1;hours+=(hi-lo)/rate/3600
            cam=c['camera']['result'].get('reviewed') or {}
            if cam.get('wrist_swap'): repairs['左右腕映射纠正']+=1
            if cam.get('head_changed'): repairs['头部相机重选']+=1
            dec=c['action_target']['result'].get('decision') or {}
            repairs[{'next_state':'整集下一帧实测目标','publisher_with_next_state_groups':'按组补实测目标','publisher':'原生动作'}.get(dec.get('kind'),'动作来源未记录')]+=1
            m=c['motion']['result'];scores['LDLJ 有数值']+=int(m.get('ldlj_median') is not None)
            vals=m.get('state_episode_metrics') or {}
            scores['关节 jerk P95 有数值']+=int(vals.get('joint_jerk_p95') is not None)
    if set(reasons)-set(cfg['gates']): raise ValueError(f'Unmapped exclusion codes: {set(reasons)-set(cfg["gates"])}')
    pre=cfg['prepublication_exclusions']; prior=sum(pre.values());remaining=n+prior
    if any(type(v)!=int or v<0 for v in pre.values()):raise ValueError('Invalid prepublication ledger')
    flow=[]
    for label,lost in [*pre.items(),*((label,reasons[k]) for k,label in cfg['gates'].items())]:
        flow.append((label,remaining,lost,remaining-lost));remaining-=lost
    if kept!=remaining:raise ValueError('Funnel does not reconcile')
    return dict(dataset=cfg['dataset'],version=cfg['version'],input=n+prior,published=n,eligible=kept,flow=flow,
                primary_reasons=reasons,split=splits,effector=tools,coverage=coverage,eligible_hours=hours,
                timed_eligible=timed,trimmed_eligible=trimmed,actions_and_camera=repairs,score_coverage=scores)

def write_report(meta,policy,out):
    cfg=json.loads(policy.read_bytes());s=summarize(meta,cfg);n=s['published'];k=s['eligible']
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        page=Path(tmp)/'report';page.mkdir();parts=[]
        parts.append(f'<h1>{escape(cfg["dataset"])} 数据清洗报告</h1><p>{escape(cfg["version"])} · {escape(cfg["admission"])}</p>')
        parts.append('<h2>训练候选</h2>'+table(['输入记录','已发布集','训练候选（含验证）','输入留存率','已发布留存率','有效主视角小时（覆盖）'],
           [[s['input'],n,k,f'{k/s["input"]:.2%}',f'{k/n:.2%}',f'{s["eligible_hours"]:.2f} h（{s["timed_eligible"]}/{k} 集）']]))
        parts.append('<h2>筛选顺序与首个排除原因</h2>'+table(['检查 / 首因','进入','筛除','留下'],s['flow']))
        parts.append('<h2>保留数据如何处理</h2>'+table(['修复或动作来源，可重叠','候选集数'],[('裁掉首尾等待',s['trimmed_eligible']),*s['actions_and_camera'].items()]))
        parts.append('<h2>质量评分</h2>'+table(['指标覆盖','训练候选中有值的集数'],s['score_coverage'].items()))
        parts.append('<h2>八项检查覆盖</h2>'+table(['检查','发布集内的逐项状态（每行合计 '+str(n)+'）'],[(LABELS[nm],' / '.join(f'{st} {cnt}' for st,cnt in counts.items())) for nm,counts in s['coverage'].items()]))
        parts.append('<h2>训练如何选择</h2>'+table(['类别','候选集数'],[*s['split'].items(),*s['effector'].items()]))
        parts.append('<h2>证据与复核</h2>')
        for case in cfg.get('cases',[]):
            parts.append('<h3>'+escape(case['title'])+'</h3><p>'+escape(case['finding'])+'</p>')
            for field in ('video','data'):
                if not case.get(field):continue
                src=(policy.parent/case[field]).resolve()
                if Path(case[field]).is_absolute() or '..' in Path(case[field]).parts or not src.is_relative_to(policy.parent.resolve()):raise ValueError('Evidence must be release-local')
                dst=page/case[field];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
                path=escape(case[field],quote=True)
                parts.append(f'<video controls preload="none" src="{path}"></video>' if field=='video' else f'<p><a href="{path}">查看数值和逐帧证据</a></p>')
            trace = case.get('trace')
            if trace:
                trace_path=(policy.parent/trace['file']).resolve()
                if not trace_path.is_relative_to(policy.parent.resolve()):
                    raise ValueError('Trace must be release-local')
                parts.append(chart(json.loads(trace_path.read_bytes())[trace['key']]))
        parts.append('<h2>统计口径</h2><p>'+escape(cfg['scope'])+'</p>')
        style='body{margin:36px auto;padding:0 22px;max-width:1080px;font:16px/1.6 system-ui;color:#20232b}h1{font-size:36px}h2{margin-top:36px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #ddd}th{background:#eef3f6}video{width:min(100%,550px)}'
        (page/'index.html').write_text('<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>数据清洗报告</title><style>'+style+'</style><main>'+''.join(parts)+'</main></html>')
        (page/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n');page.rename(out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('metadata','policy','output'):p.add_argument(arg,type=Path)
    a=p.parse_args();write_report(a.metadata,a.policy,a.output)
