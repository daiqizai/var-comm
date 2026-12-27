"""The only forward messages are a WebP, an indexed WebP or a framed layout plus indexed WebP."""
from typing import NamedTuple
import re
import zlib

import cv2
import numpy as np

from vision import measure


class Box(NamedTuple):
    x: float
    y: float
    text: str
    confidence: float
    color: str = ''


COLORS = ('','red','orange','yellow','green','teal','cyan','blue','purple','pink')
QUALITIES = (100, 95, 90, 85, 80, 75, 70, 65, 60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 12, 10, 8, 6, 4, 2, 1)
BUDGETS = (1000, 1400)


def cell(x, y):
    return min(3, max(0, int(y*4)))*4 + min(3, max(0, int(x*4)))


def bounds(i):
    # 1/40 of the frame as a halo. Normalized coordinates are shared by all receivers.
    x, y = i%4/4, i//4/4
    return max(0,x-.025), max(0,y-.025), min(1,x+.275), min(1,y+.275)


def crop(im, i):
    h,w = im.shape[:2]
    x,y,r,b = bounds(i)
    return im[round(y*h):round(b*h), round(x*w):round(r*w)]


def webp(im, cap):
    # Choose largest feasible resolution rung, then highest fitting preset at that size.
    h,w = im.shape[:2]
    scale = 1.
    while True:
        a = im if scale == 1 else cv2.resize(im, (max(1,round(w*scale)), max(1,round(h*scale))),
                                             interpolation=cv2.INTER_AREA)
        def encode(q):
            ok, blob = cv2.imencode('.webp', a, [cv2.IMWRITE_WEBP_QUALITY,q])
            if not ok:
                raise ValueError('WebP encode')
            return blob.tobytes()
        if len(encode(1)) <= cap:
            for q in QUALITIES:
                blob = encode(q)
                if len(blob) <= cap:
                    return blob
        scale *= .83
        if min(h,w)*scale < 8:
            return b''


def indexed(im, i, cap):
    if cap < 45:
        return b''
    data = webp(crop(im,i),cap-1)
    return bytes([i])+data if data else b''


def palette(hsv, x, y):
    h,w = hsv.shape[:2]
    a = hsv[max(0,int((y-.06)*h)):int((y+.06)*h)+1,
            max(0,int((x-.06)*w)):int((x+.06)*w)+1]
    pixels = a[(a[:,:,1]>75)&(a[:,:,2]>65)]
    if len(pixels)<4:
        return ''
    hue = np.bincount(pixels[:,0]).argmax()
    return COLORS[1 + sum(hue>k for k in (6,19,35,77,87,98,127,153))] if hue<172 else 'red'


def perceive(cache, im, tile=None):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    l,t,r,b = (0,0,1,1) if tile is None else bounds(tile)
    return [Box(l+x*(r-l),t+y*(b-t),s,c,palette(hsv,x,y))
            for x,y,s,c in measure(cache,im)]


def receive(cache, payload, local):
    if not payload:
        return []
    tile = payload[0] if local else None
    data = payload[1:] if local else payload
    decoded = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if decoded is None or not data.startswith(b'RIFF') or int.from_bytes(data[4:8],'little')+8 != len(data):
        raise ValueError("Invalid WebP packet")
    return perceive(cache,decoded,tile)


def prior(im, boxes):
    edges = cv2.Canny(im,60,150)
    scores = [float(crop(edges,i).mean())/35 for i in range(16)]
    for b in boxes:
        scores[cell(b.x,b.y)] += b.confidence * (1. if re.search(r'\d',b.text) else .32)
    return sorted(range(16),key=lambda i:-scores[i])


def layout(boxes, cap):
    # 16-bit frame length including itself, then zlib records (x,y,confidence,color,UTF8,NUL).
    def rank(b):
        return (len(b.text)<=32, bool(re.search(r'\d',b.text)), b.confidence)
    def record(b):
        fields = [round(255*v) for v in (b.x,b.y,b.confidence)]
        return bytes(fields+[COLORS.index(b.color)])+b.text.replace('\0','').encode()+b'\0'
    def frame(data):
        blob = zlib.compress(data,9)
        return (len(blob)+2).to_bytes(2,'big')+blob
    data = b''.join(map(record,boxes))
    if len(frame(data))>cap:
        data = b''
        for b in sorted(boxes,key=rank,reverse=True):
            trial = data+record(b)
            if len(frame(trial))<=cap:
                data = trial
    return frame(data)


def unpack(packet):
    n = int.from_bytes(packet[:2],'big')
    data = zlib.decompress(packet[2:n])
    boxes = []
    while data:
        x,y,c,k = data[:4]
        word,data = data[4:].split(b'\0',1)
        boxes.append(Box(x/255,y/255,word.decode(),c/255,COLORS[k]))
    return boxes,packet[n:]
