#!/usr/bin/env python3
"""The brain's plans alone on Nav2's TB3 map (no ROS, no Gazebo): the five legs of
`tb3_compare.py`, and how near the plans come to the map's walls.

    python3.12 scripts/ros2/tb3_plan_clearance.py target/release/examples/nav_brain --radius 0.25 --cell 0.1 [--clearance 0.3]
"""
import json, subprocess, sys, math
import numpy as np
from PIL import Image
D='/opt/ros/jazzy/share/nav2_bringup/maps/tb3_sandbox.pgm'
im=np.array(Image.open(D))  # row 0 = top (y max)
h,w=im.shape
data=[]
for r in range(h-1,-1,-1):  # ROS: row 0 = y min
    for v in im[r]:
        data.append(100 if v<100 else (0 if v>250 else -1))
cells=np.argwhere(im[::-1]<100)*0.05-10+0.025
def wall(x,y): return float(np.min(np.hypot(cells[:,1]-x,cells[:,0]-y))-0.025)
legs=[((-2.0,-0.5),(1.8,0.5)),((1.8,0.5),(0.5,1.8)),((0.5,1.8),(-0.5,-1.8)),((-0.5,-1.8),(-1.8,0.5)),((-1.8,0.5),(0.55,-0.55))]
args=sys.argv[2:]
p=subprocess.Popen([sys.argv[1]]+args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
def send(o): p.stdin.write(json.dumps(o)+"\n"); p.stdin.flush()
send({"map":{"resolution":0.05,"origin":[-10,-10],"width":w,"height":h,"data":data}})
tot=[]
for li,(a,b) in enumerate(legs):
    T=10.0*li
    send({"goal":list(b)})
    send({"t":T,"x":a[0],"y":a[1],"yaw":0.0,"vx":0,"vy":0,"plan":False,"angle_min":-math.pi,"angle_increment":2*math.pi/360,"range_max":8.0,"ranges":[None]*360})
    p.stdout.readline()
    send({"t":T+0.1,"x":a[0],"y":a[1],"yaw":0.0,"vx":0,"vy":0,"plan":False,"path_to":list(b),"angle_min":-math.pi,"angle_increment":2*math.pi/360,"range_max":8.0,"ranges":[None]*360})
    r=json.loads(p.stdout.readline())
    path=r["path"]
    pts=[]
    for (t0,x0,y0),(t1,x1,y1) in zip(path,path[1:]):
        for k in range(5): pts.append((x0+(x1-x0)*k/5,y0+(y1-y0)*k/5))
    m=min(wall(x,y) for x,y in pts[3:]) if len(pts)>3 else float('nan')
    L=sum(math.hypot(x1-x0,y1-y0) for (_,x0,y0),(_,x1,y1) in zip(path,path[1:]))
    ws=[wall(x,y) for x,y in pts[3:]]
    tot.append((m,L,path[-1][0]-path[0][0],r["path_ms"],ws))
    print(f"{a}->{b}: wall {m:.2f} m, length {L:.2f} m, {path[-1][0]-path[0][0]:.1f} s, {r['path_ms']:.0f} ms")
allw=[x for t in tot for x in t[4]]
print("min wall %.2f, length %.2f, time %.1f, share of the way under 0.45 m from a wall %.0f%%, median %.2f m"%(min(t[0] for t in tot),sum(t[1] for t in tot),sum(t[2] for t in tot),100*sum(x<0.45 for x in allw)/len(allw),sorted(allw)[len(allw)//2]))
