"""Render release-local frame traces as offline SVG. Keep gaps in measured data visible."""
from html import escape
import math

def chart(trace):
    lo, hi = trace['lo'], trace['hi']
    series = trace['series']
    if hi <= lo or any(len(s['y']) != hi-lo for s in series):
        raise ValueError('Trace interval must cover exactly one value per frame')
    threshold = trace.get('threshold')
    values = [v for s in series for v in s['y'] if v is not None and math.isfinite(v)]
    if not values: return '<p>当前帧段无可绘制数值。</p>'
    low = min([0, *values])
    high = max([low+1e-9, *values] + ([] if threshold is None else [threshold]))
    def x(frame): return 66+(frame-lo)/max(1, hi-lo-1)*604
    def y(value): return 145-(value-low)/(high-low)*118
    parts = ['<svg role="img" aria-label="已复核帧段的动作曲线" viewBox="0 0 700 180" style="display:block;width:min(100%,700px)">']
    parts.append(f'<text x="4" y="15">{escape(trace["unit"])}</text>')
    for value in (low,(low+high)/2,high):
        parts.append(f'<path d="M66 {y(value)}H670" stroke="#dde4e7"/><text x="4" y="{y(value)+4}">{value:.3g}</text>')
    if threshold is not None:
        parts.append(f'<path d="M66 {y(threshold)}H670" stroke="#be571d" stroke-dasharray="6 4"/>')
    focus=trace.get('focus')
    if focus is not None and lo<=focus<hi:
        parts.append(f'<path d="M{x(focus)} 25V146" stroke="#454851" stroke-dasharray="3 4"/>')
    legend=[]
    for idx,s in enumerate(series):
        color=('#065a8c','#24824b','#a34872','#7055a8')[idx%4];commands=[];start=True
        for i,v in enumerate(s['y']):
            if v is None or not math.isfinite(v): start=True;continue
            commands.append(f'{"M" if start else "L"}{x(lo+i):.1f} {y(v):.1f}');start=False
        parts.append(f'<path d="{" ".join(commands)}" fill="none" stroke="{color}" stroke-width="2"/>')
        legend.append(f'<span style="color:{color}">{escape(s["label"])}</span>')
    parts.append(f'<text x="66" y="169">帧 {lo}</text><text x="670" y="169" text-anchor="end">{hi-1}</text></svg>')
    if threshold is not None:legend.append(f'横虚线为阈值 {threshold:.4g}')
    if focus is not None:legend.append(f'复核帧 {focus}')
    return ''.join(parts)+'<p>'+' · '.join(legend)+'</p>'
