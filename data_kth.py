"""KTH action clips, official person split and motion sampling."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
import re
import zipfile

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
ROOT = Path('data')
BASE = 'https://www.csc.kth.se/cvap/actions/'
ACTIONS = ['walking','jogging','running','boxing','handclapping','handwaving']
NAMES = ['Walking','Jogging','Running','Boxing','Hand clapping','Hand waving']
PEOPLE = {'train': [11,12,13,14,15,16,17,18],
          'validation': [19,20,21,23,24,25,1,4],
          'test': [22,2,3,5,6,7,8,9,10]}
STEPS = 12
HEIGHT, WIDTH = 24, 32

def download(root=ROOT):
    root.mkdir(exist_ok=True)
    def get(filename):
        target = root / filename
        if target.is_file() and (filename.endswith('.txt') or zipfile.is_zipfile(target)):
            return
        tmp = root / (filename+'.part')
        urlretrieve(BASE+filename,tmp)
        if filename.endswith('.zip') and not zipfile.is_zipfile(tmp):
            raise ValueError(f'Invalid archive {filename}')
        tmp.replace(target)
        print('Downloaded',filename,flush=True)
    names = ['00sequences.txt']+[k+'.zip' for k in ACTIONS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get,names))

def annotations(path):
    lookup = {}
    for line in Path(path).read_text(encoding='latin1').splitlines():
        if not line.startswith('person') or '*missing*' in line:
            continue
        key = line.split()[0]
        intervals = [(int(a),int(b)) for a,b in re.findall(r'(\d+)-(\d+)',line)]
        assert intervals and all(0 < a <= b for a,b in intervals)
        lookup[key] = intervals
    assert len(lookup)==599 and sum(map(len,lookup.values()))==2391
    return lookup

def decode(video, limit=None):
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        while limit is None or len(frames)<limit:
            ok,frame = cap.read()
            if not ok:
                break
            frames.append(gray(frame))
    finally:
        cap.release()
    if len(frames)<3:
        raise ValueError(f'Too few decodable frames in {video}')
    return np.stack(frames)

def gray(frame):
    small = cv2.resize(frame,(80,60),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)

def motion(frames):
    """Twelve pairs two source frames apart. Input is grayscale at ~25 fps."""
    if len(frames)<STEPS+2:
        raise ValueError('Use at least 14 frames of a single action')
    # A fixed two-frame gap preserves speed even for variable length clips.
    pad = int(len(frames)*.08)
    if len(frames)-2*pad<STEPS+2:
        pad=0
    indices = np.linspace(pad,len(frames)-3-pad,STEPS).round().astype(int)
    channels=[]
    for i in indices:
        a,b = frames[i],frames[i+2]
        flow = cv2.calcOpticalFlowFarneback(a,b,None,.5,2,11,2,5,1.1,0)
        diff = cv2.absdiff(a,b).astype('float32')/64
        z = np.dstack([diff,flow/3])
        z = cv2.resize(z,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
        channels.append(z.transpose(2,0,1))
    return np.clip(np.stack(channels),-3,3).astype(np.float16)

def process(key,frames,intervals):
    person,action,scene = key.split('_')
    subject = int(person[6:])
    split = next(k for k,v in PEOPLE.items() if subject in v)
    clips,rows=[],[]
    for number,(start,end) in enumerate(intervals,1):
        last = min(end,len(frames))
        if last-start+1<STEPS+2:
            raise ValueError(f'Invalid annotation {key}: {start}-{end}, {len(frames)} frames')
        clips.append(motion(frames[start-1:last]))
        rows.append(dict(id=f'{key}_{number}',person=subject,action=action,scene=scene,
                         split=split,start=start,end=last,annotated_end=end,video_frames=len(frames)))
    return np.stack(clips),rows

def build_dataset(root=ROOT):
    cache = root/'motion.npz'
    if not cache.exists():
        download(root)
        lookup = annotations(root/'00sequences.txt')
        found = {}
        for action in ACTIONS:
            print('Processing',action,flush=True)
            with zipfile.ZipFile(root/(action+'.zip')) as archive, TemporaryDirectory() as tmp:
                for name in sorted(archive.namelist()):
                    key = Path(name).stem.split('_uncomp')[0]
                    if key not in lookup or not name.lower().endswith('.avi'):
                        continue
                    path = Path(tmp)/'one.avi'
                    path.write_bytes(archive.read(name))
                    found[key] = process(key,decode(path),lookup[key])
        assert set(found)==set(lookup)
        keys=sorted(found)
        x = np.concatenate([found[k][0] for k in keys])
        meta = pd.DataFrame([row for k in keys for row in found[k][1]])
        np.savez_compressed(cache,x=x,meta=meta.to_json(orient='records'))
    import json
    with np.load(cache,allow_pickle=False) as saved:
        x = saved['x']
        meta = pd.DataFrame(json.loads(str(saved['meta'])))
    assert x.shape==(2391,STEPS,3,HEIGHT,WIDTH) and meta.id.is_unique
    assert meta.groupby('person').split.nunique().max()==1
    return x,meta
