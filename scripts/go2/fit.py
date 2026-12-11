#!/usr/bin/env python3
"""How well body models predict the Go2: from logged frames (go2_thor.py
--frames), each model follows the plan for 1 s from the logged state; the
error is to where the Go2 really was.

    python3 scripts/go2/fit.py FRAMES_DIR
"""
import json,glob,math,sys
sys.path.insert(0,'scripts/go2'); import go2_thor as G
import numpy as np
def yaw(q):
    w,x,y,z=q[3:7]; return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def sim(p0,v0,h0,plan,t0,T,tau,lim,turn_gain=None):
    p=np.array(p0,float); v=np.array(v0,float); h=h0; dt=0.01; t=t0
    while t<t0+T-1e-9:
        u=(G.plan_at(plan,t+dt)-G.plan_at(plan,t))/dt
        if lim:
            if np.linalg.norm(u)>1e-6:
                err=(math.atan2(u[1],u[0])-h+math.pi)%(2*math.pi)-math.pi
                h+=max(-lim[3]*dt,min(lim[3]*dt,err))
            c,s=math.cos(h),math.sin(h)
            f=max(-lim[2],min(lim[0],c*u[0]+s*u[1])); sd=max(-lim[1],min(lim[1],-s*u[0]+c*u[1]))
            u=np.array([c*f-s*sd,s*f+c*sd])
        if tau>0: v+= (u-v)*(dt/tau)
        else: v=u
        p+=v*dt; t+=dt
    return p
errs={}
models={'exact':(0,None),'lag0.3':(0.3,None),'lag0.3+lim':(0.3,(1,0.4,0.3,1.0)),'lag0.2':(0.2,None),'lag0.5':(0.5,None)}
for f in glob.glob(sys.argv[1]+'/*_*.json'):
    L=json.load(open(f))['log']
    for k in range(1,len(L)-10):
        e=L[k]; pl=e['plan']
        if not pl or len(pl)<11: continue
        t=e['t']; p=e['q'][:2]; v=[(e['q'][0]-L[k-1]['q'][0])/0.1,(e['q'][1]-L[k-1]['q'][1])/0.1]
        # plan times are absolute (t0-based); shift
        tp0=pl[0][0]
        actual=np.array(L[k+10]['q'][:2])
        for m,(tau,lim) in models.items():
            q=sim(p,v,yaw(e['q']),pl,tp0+ (0 if True else 0),1.0,tau,lim)
            errs.setdefault(m,[]).append(np.linalg.norm(q-actual))
for m,E in errs.items():
    E=np.array(E); print(f'{m:12s} n {len(E)} median {np.median(E):.3f} p90 {np.percentile(E,90):.3f} mean {E.mean():.3f}')
