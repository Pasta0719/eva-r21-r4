import math

def motion(t):
    phase=t%18
    pose='smile' if 11<phase<14 else 'focus' if 15<phase<17 else 'normal'
    blink=max(0,1-abs((t%4.7)-2.1)/.13)
    return pose, math.sin(t*1.7)*5, math.sin(t*1.2)*1.8, blink, math.sin(t*.9)

def mouth_level(rms):
    return min(1,max(0,(rms-.006)*14))
