"""Continuous inverse deformation rig. Original pixels, no pose swaps."""
import numpy as np
import cv2
import math
from pathlib import Path
ROOT=Path(__file__).parent
# Elliptical influence masks: center, radius, pivot, independent control.
BONES={
 'ring':(434,102,145,75,434,105),
 'ribbon_l':(206,254,155,205,347,96),
 'ribbon_r':(614,254,150,205,501,96),
 'head':(402,242,91,88,398,308),
 'hair_l':(341,269,32,56,351,198),
 'hair_r':(461,255,32,61,450,191),
 'arm_l':(276,382,68,55,343,335),
 'arm_r':(553,365,115,60,431,331),
 'sleeve_l':(262,465,79,100,314,385),
 'sleeve_r':(501,410,115,104,458,345),
 'skirt':(403,525,218,100,365,434),
 'leg_l':(333,642,48,163,320,492),
 'leg_r':(437,602,86,133,382,484),
}
class Rig:
 def __init__(self):
  self.src=cv2.imdecode(np.frombuffer((ROOT/'assets'/'normal.webp').read_bytes(), dtype=np.uint8),cv2.IMREAD_UNCHANGED)
  if self.src.shape[2]!=4: raise ValueError('RGBA required')
  self.y,self.x=np.mgrid[:840,:840].astype(np.float32)
  self.fields={}
  for name,(cx,cy,rx,ry,px,py) in BONES.items():
   r=((self.x-cx)/rx)**2+((self.y-cy)/ry)**2
   w=np.maximum(0,1-r)**2
   self.fields[name]=(w,(self.y-py)*w,-(self.x-px)*w)
  self.eyes=[self.mask(363,249,19,18),self.mask(423,239,20,18)]
  self.mouth=self.mask(392,282,14,12)
 def mask(self,cx,cy,rx,ry):
  return np.maximum(0,1-((self.x-cx)/rx)**2-((self.y-cy)/ry)**2)**2
 def render(self,t,blink=0,gaze=0,mouth=0,expression=0):
  x=self.x.copy();y=self.y.copy()
  for i,(name,(w,dx,dy)) in enumerate(self.fields.items()):
   a=math.sin(t*(1.1+i%3*.22)+i*.71)*(.045 if 'ribbon' in name else .025)
   if name=='head':a+=expression*.025
   x+=dx*a;y+=dy*a
   if name=='ring':y+=w*math.sin(t*1.3)*4
  for mask,cy in zip(self.eyes,(249,239)):
   y+=(self.y-cy)*mask*blink*4.5;x-=mask*gaze*4
  y+=(self.y-282)*self.mouth*(1-mouth*2.2);x-=self.mouth*expression*(self.x-392)*.3
  return cv2.remap(self.src,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
