"""Compare published YAM model frames with the existing state labels."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as Rot

SIDES = {'left': (slice(0, 6), slice(14, 21)), 'right': (slice(7, 13), slice(21, 28))}


def vec(s, default='0 0 0'):
    return np.fromstring(s or default, sep=' ')


def compose(p, r, translation, rotation):
    return p + np.einsum('nij,j->ni', r.as_matrix(), translation), r * rotation


def urdf(q, path, prefix=''):
    root = ET.parse(path).getroot()
    nodes = {e.get('name'): e for e in root.findall('joint')}
    p = np.zeros((len(q), 3)); r = Rot.identity(len(q))
    chain = []
    for k in range(1, 7):
        node = nodes[prefix + 'joint' + str(k)]
        assert node.get('type') == 'revolute'
        if chain:
            assert node.find('parent').get('link') == chain[-1]
        origin = node.find('origin')
        pos = vec(origin.get('xyz'))
        orient = Rot.from_euler('xyz', vec(origin.get('rpy')))
        p, r = compose(p, r, pos, orient)
        axis = vec(node.find('axis').get('xyz'))
        r = r * Rot.from_rotvec(q[:, k-1, None] * axis/np.linalg.norm(axis))
        chain.append(node.find('child').get('link'))
    return p, r, chain[-1]


def mj_rotation(node):
    if node.get('quat') is not None:
        return Rot.from_quat(vec(node.get('quat'))[[1, 2, 3, 0]])
    if any(node.get(attr) is not None for attr in ('euler','axisangle','xyaxes','zaxis')):
        raise ValueError('Model uses an unsupported MJCF rotation representation')
    return Rot.identity()


def mjcf(q, path):
    root = ET.parse(path).getroot()
    parents = {c: p for p in root.iter() for c in p}
    end_body = parents[root.find(".//joint[@name='joint6']")]
    stack = [end_body]
    while parents[stack[-1]].tag == 'body':
        stack.append(parents[stack[-1]])
    p = np.zeros((len(q), 3)); r = Rot.identity(len(q)); visited = []
    for node in reversed(stack):
        p, r = compose(p, r, vec(node.get('pos')), mj_rotation(node))
        for joint in node.findall('joint'):
            k = int(joint.get('name')[5:]); visited.append(k)
            axis = vec(joint.get('axis'), '0 0 1'); pivot = vec(joint.get('pos'))
            delta = Rot.from_rotvec(q[:, k-1,None] * axis/np.linalg.norm(axis))
            r_next = r * delta
            p = p + r.apply(pivot) - r_next.apply(pivot)
            r = r_next
    assert visited == list(range(1,7)), visited
    frames = {'body:'+end_body.get('name'): (p,r)}
    for site in end_body.findall('site'):
        frames['site:'+site.get('name')] = compose(p, r, vec(site.get('pos')), mj_rotation(site))
    return frames


def model_frames(q, assets, side):
    out = {}
    for f, p in [('i2rt_yam_v1.urdf',''),('i2rt_station_linear.urdf', side+'_'),('ai2_yam.urdf','')]:
        xyz,r,frame = urdf(q,assets/f,p)
        out[f+':'+frame] = (xyz,r)
    for f in ['ai2_yam.xml','ai2_yam_4310.xml']:
        out.update({f+':'+k:v for k,v in mjcf(q,assets/f).items()})
    return out


def errors(p,r,x,order='xyzw'):
    g = Rot.from_quat(x[:,3:] if order=='xyzw' else x[:,[4,5,6,3]])
    return np.linalg.norm(x[:,:3]-p,axis=1), (r.inv()*g).magnitude() * 180/np.pi


def summary(v):
    return ' '.join('%g' % p for p in np.percentile(v, [50,95,100]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('samples',type=Path); p.add_argument('assets',type=Path)
    a = p.parse_args()
    with np.load(a.samples) as d:
        ids = sorted(int(k.split('.')[0]) for k in d.files if k.endswith('.frame_index'))
        for side, (j, ee) in SIDES.items():
            print(side)
            q = np.concatenate([d[f'{i}.observation.state'][:,j] for i in ids]).astype(float)
            target = np.concatenate([d[f'{i}.state_unified'][:,ee] for i in ids]).astype(float)
            for name, (xyz,r) in model_frames(q,a.assets,side).items():
                p_error, r_error = errors(xyz,r,target)
                _, r_wxyz = errors(xyz,r,target,'wxyz')
                local = r.inv().apply(target[:,:3]-xyz)
                local_rot = r.inv()*Rot.from_quat(target[:,3:])
                fixed = local_rot.mean()
                resid = (fixed.inv()*local_rot).magnitude()*180/np.pi
                print(name, 'position(mm)',summary(p_error*1000),'rot(deg)',summary(r_error),
                      'wxyz median',float(np.median(r_wxyz)))
                print('  tool offset mm', np.median(local,axis=0)*1000, 'p residual mm', summary(np.linalg.norm(local-np.median(local,axis=0),axis=1)*1000),
                      'quat', fixed.as_quat(), 'r residual deg', summary(resid))


if __name__=='__main__':
    main()
