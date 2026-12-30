"""Classify one short video or display rolling webcam predictions."""
from activity import NAMES, Recognizer, torch
from data_kth import gray, motion
# %% inference
import time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

def resample(frames, fps):
    if not np.isfinite(fps) or fps<=0:
        raise ValueError('A positive source frame rate is required')
    count=int(round(len(frames)*25/fps))
    if count<14:
        raise ValueError('Use at least 0.56 seconds of footage')
    return np.asarray(frames)[np.linspace(0,len(frames)-1,count).round().astype(int)]

def video_input(path):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0:
            raise ValueError('Check the video format and frame rate')
        while len(frames)<min(int(6*fps),900):
            ok,frame=cap.read()
            if not ok:
                break
            frames.append(gray(frame))
    finally:
        cap.release()
    return resample(frames,fps)

def classify(frames,recognizer):
    x=torch.from_numpy(motion(frames)[None]).float()
    return pd.DataFrame({m:p[0] for m,p in recognizer.predict(x).items()},index=NAMES).T

def classify_video(path,recognizer):
    return classify(video_input(path),recognizer)

# %% webcam
def webcam(recognizer,device=0):
    cap=cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError('Camera unavailable. Use a local video file or Colab instead.')
    recent=deque()
    status='Collecting 2 seconds of motion'
    last=0.
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            now=time.monotonic()
            recent.append((now,gray(frame)))
            while now-recent[0][0]>2.2:
                recent.popleft()
            if now-last>.35 and now-recent[0][0]>=2 and len(recent)>=14:
                ts,imgs=zip(*recent)
                grid=np.arange(50)/25+now-1.96
                near=np.abs(np.asarray(ts)[:,None]-grid[None,:]).argmin(0)
                row=classify(np.stack(imgs)[near],recognizer).loc[recognizer.selected]
                status=f'{row.idxmax()}  {row.max():.0%}  |  {recognizer.selected}'
                last=now
            cv2.putText(frame,status,(12,34),cv2.FONT_HERSHEY_SIMPLEX,.72,(40,230,140),2)
            cv2.imshow('KTH activity demo - Q to close',frame)
            if cv2.waitKey(1)&255 in (ord('q'),27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--video',type=Path)
    group.add_argument('--webcam',action='store_true')
    args=parser.parse_args()
    recognizer=Recognizer(Path(__file__).resolve().parent/'results')
    if args.webcam:
        webcam(recognizer)
    else:
        probs=classify_video(args.video,recognizer)
        print(probs.round(3).to_string())
        row=probs.loc[recognizer.selected]
        print(f'{recognizer.selected} | {row.idxmax()} | softmax {row.max():.1%}')
