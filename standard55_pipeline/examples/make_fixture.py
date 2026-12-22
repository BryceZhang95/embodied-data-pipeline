"""Make two tiny local episodes sharing an MP4; episode 1 has a real mask transition."""

import json
import sys
from pathlib import Path

import av
import numpy as np

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=False)
n, fps = 45, 30
with av.open(str(root / "head.mp4"), "w") as output:
    stream = output.add_stream("mpeg4", rate=fps)
    stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
    for i in range(n * 2):
        frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i, dtype="uint8"), format="rgb24")
        for packet in stream.encode(frame):
            output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)
rows = []
for eid in (0, 1):
    clock = np.arange(n) / fps
    s = np.zeros((n, 55), "float32")
    s[:, 0] = np.sin(clock)
    mask = np.zeros_like(s)
    mask[:, :7] = 1
    if eid == 1:
        mask[n // 2, 6] = 0
    np.savez(
        root / f"{eid}.npz",
        timestamp=clock,
        state=s,
        action=s + 0.001 * mask,
        mask_state=mask,
        mask_action=mask,
        # The raw adapter uses sensor fields, never the prebuilt 55D columns.
        joint_deg=np.rad2deg(s[:, :6]),
        width_mm=np.linspace(0, 80, n),
        command_closed=np.linspace(1, 0, n),
    )
    rows.append(dict(id=eid, frames=n, first_frame=eid * n))
(root / "episodes.json").write_text(json.dumps(dict(fps=fps, shape=[48, 64, 3], episodes=rows)))
