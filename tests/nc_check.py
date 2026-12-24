"""The Lead's own check of the final G-code: .NC text -> simulation -> dimensions from the drawing.

    python tests/nc_check.py <folder with T01/*.NC and M01/*.NC>

It shares no code with cncid on purpose: a mistake in the contracts, the writer or the Verifier shows up here.
Only for T01_motor_shaft and M01_mounting_plate, whose drawings are typed in below.
"""
import math
import re
import sys

import numpy as np
from shapely.geometry import Polygon,LineString,Point,box
from shapely.ops import unary_union
def moves(path):
    """[(tool name, dia factor, [(rapid, start, end)])] with arcs as 0.5 degree chords; X as radius"""
    out=[];names={};g=0;pos=[None]*3;turn=False;cyc=None;cur=None
    for l in open(path,newline='').read().replace('\r','').split('\n'):
        m=re.match(r'\(T(\d{3})\d* \| (\S+) ',l)
        if m: names[int(m[1])]=m[2]; continue
        if l.startswith('(') or not l or l=='%': continue
        if re.match(r'N\d+$',l): continue
        if l in('M34','M35'): turn=l=='M34'; continue
        m=re.match(r'T(\d{3}) (?:T\d+ )?M6',l)
        if m: cur=names[int(m[1])]; out.append((cur,[]));continue
        if 'G28' in l: pos=[None]*3; g=0; 
        if 'G28' in l:
            if cur: out.append((cur,[]))
            continue
        w={a:float(v) for a,v in re.findall(r'([XYZIJKRQ])(-?\d*\.?\d+)',l)}
        for c in re.findall(r'G(\d+)',l):
            if int(c) in(0,1,2,3): g=int(c)
        if re.match(r'(G9[267]|M|S|B|C|G5)',l): continue
        if 'G80' in l: cyc=None; continue
        if 'G83' in l: cyc=(w['Z'],pos[2]); w.pop('Z')
        k=.5 if turn else 1
        new=[w['X']*k if 'X' in w else pos[0], w.get('Y',pos[1]), w.get('Z',pos[2])]
        if cyc:
            r=out[-1][1]; r.append((1,pos,new)); lo=[new[0],new[1],cyc[0]]; r+= [(0,new,lo),(1,lo,new)]; pos=new; continue
        if not({'X','Y','Z'}&set(w)): continue
        if None in pos: pos=[n if p is None else n for p,n in zip(pos,new)]; continue
        r=out[-1][1]
        if g<2: r.append((g==0,pos,new))
        else:
            a,b=(0,2) if turn else (0,1); c=(pos[a]+w['I'],pos[b]+w['K' if turn else 'J'])
            t0=math.atan2(pos[b]-c[1],pos[a]-c[0]);t1=math.atan2(new[b]-c[1],new[a]-c[0]); rad=math.hypot(pos[a]-c[0],pos[b]-c[1])
            assert abs(rad-math.hypot(new[a]-c[0],new[b]-c[1]))<.003,(l,pos,new)
            ccw=(g==3) != turn      # in (x,z) order G18 looks mirrored
            d=(t1-t0)%(2*math.pi) if ccw else -((t0-t1)%(2*math.pi)); n=max(2,int(abs(d)/math.radians(2))); p=pos
            for i in range(1,n+1):
                q=[pos[j]+(new[j]-pos[j])*i/n for j in range(3)]; q[a]=c[0]+rad*math.cos(t0+d*i/n); q[b]=c[1]+rad*math.sin(t0+d*i/n)
                r.append((False,p,q)); p=q
        pos=new
    return out
bad=0
def say(name,v,lim):
    global bad; ok=v<=lim; bad+=not ok; print(f"  {name:46} {v:8.4f}  limit {lim}  {'ok' if ok else 'BAD'}")
print("T01 shaft, from the two .NC files")
half=lambda pts: Polygon([(0,pts[0][1])]+pts+[(0,pts[-1][1])])
stock=box(0,-162,22.5,2)
nose={'OD_ROUGH_CNMG':(.8,95,80,12),'OD_FINISH_DNMG':(.4,93,55,11)}
def insert(p,r,lead,eps,edge):          # nose circle plus the two edges behind it
    c=Point(p[0]+r,p[2]+r).buffer(r,64); q=[c]
    for t in (lead,lead+eps):
        t=math.radians(t); q.append(Point(p[0]+r+(edge-2)*math.sin(t),p[2]+r-(edge-2)*math.cos(t)).buffer(r,64))
    return unary_union(q).convex_hull
air=0
for f,flip in(("T01/T01_motor_shaft_OP10.NC",False),("T01/T01_motor_shaft_OP20.NC",True)):
    for tool,ms in moves(sys.argv[1]+'/'+f):
        cut=[]
        for rapid,a,b in ms:
            if tool in nose:
                s=unary_union([insert(p,*nose[tool]) for p in(a,b)]).convex_hull
            else: s=unary_union([box(p[0],p[2],p[0]+8,p[2]+1.6) for p in(a,b)]).convex_hull
            if flip: s=Polygon([(x,-160-z) for x,z in s.exterior.coords])
            if rapid: air=max(air,s.buffer(-.01).intersection(stock).area)
            else: stock=stock.difference(s)
arc=lambda c,r,a0,a1:[(c[0]+r*math.cos(math.radians(a0+(a1-a0)*i/40)),c[1]+r*math.sin(math.radians(a0+(a1-a0)*i/40))) for i in range(41)]
design=half([(9,0),(10,-1),(10,-30),(14,-30),(15,-31),(15,-60),(14.3,-60),(14.3,-61.6),(15,-61.6)]+arc((16,-69),1,180,270)+[(19,-70),(20,-71),(20,-109),(19,-110)]+arc((16,-111),1,90,180)+[(15,-159),(14,-160)])
def depth(region,ref):   # how far the region reaches from the reference solid's boundary
    lo=0
    for p in (region.geoms if hasattr(region,'geoms') else [region]):
        if p.is_empty or not hasattr(p,'exterior'): continue
        if p.area>1e-7: lo=max(lo,max(ref.exterior.distance(Point(q)) for q in p.segmentize(.05).exterior.coords))
    return lo
corner=unary_union([box(10,-30,10.42,-29.58),box(14.3,-60.11,14.41,-59.9),box(14.3,-61.61,14.41,-61.49)])
say("gouge, mm",depth(design.difference(stock),design),.005)
left=stock.difference(design); say("material left outside the 3 sharp corners, mm",depth(left.difference(corner),design),.02); say("material left in the sharp corners, mm",depth(left,design),.17)
say("rapid through material, mm2",air,.01)
print("M01 plate, from the two .NC files")
h=.25; X=np.arange(-80+h/2,80,h);Y=np.arange(-55+h/2,55,h);XX,YY=np.meshgrid(X,Y,indexing='ij'); top=np.full(XX.shape,2.0); rap=0
R={'D80_FACEMILL_R0.8':(40,.8),'D20_ENDMILL':(10,0),'D10_ENDMILL':(5,0),'D9_DRILL_STUB':(4.5,'t'),'D8_DRILL_STUB':(4,'t')}
def run(path,H,xs,ys):
    global rap
    for tool,ms in moves(path):
        r,cr=R[tool]
        for rapid,a,b in ms:
            i0,i1=np.searchsorted(xs,[min(a[0],b[0])-r,max(a[0],b[0])+r]);j0,j1=np.searchsorted(ys,[min(a[1],b[1])-r,max(a[1],b[1])+r])
            if i0>=i1 or j0>=j1: continue
            x=xs[i0:i1,None];y=ys[None,j0:j1];dx,dy=b[0]-a[0],b[1]-a[1];L=dx*dx+dy*dy
            t=np.clip(((x-a[0])*dx+(y-a[1])*dy)/L,0,1) if L else np.zeros((i1-i0,j1-j0))
            d=np.hypot(x-a[0]-t*dx,y-a[1]-t*dy); z=np.minimum(a[2],b[2]) if not L else a[2]+t*(b[2]-a[2])
            z=z+(d/math.tan(math.radians(59)) if cr=='t' else np.where(d>r-cr,cr-np.sqrt(np.maximum(cr**2-(d-r+cr)**2,0)),0) if cr else 0)
            V=H[i0:i1,j0:j1]; m=d<=r
            if rapid: rap=max(rap,float(np.max(np.where(m,V-z,0))))
            else: V[m]=np.minimum(V,np.broadcast_to(z,V.shape))[m]
run(sys.argv[1]+"/M01/M01_mounting_plate_OP10.NC",top,X,Y)
# signed distance to walls, from the drawing. The real chain turned the part 180 degrees about Z at most: the drawing is symmetric to that
rr=lambda a,b,r: np.hypot(np.maximum(abs(XX)-(a-r),0),np.maximum(abs(YY)-(b-r),0))+np.minimum(np.maximum(abs(XX)-(a-r),abs(YY)-(b-r)),0)-r
D=np.zeros(XX.shape); wall=np.full(XX.shape,9e9)
def put(sd,z): 
    global D,wall; D=np.where(sd<0,np.minimum(D,z),D); wall=np.minimum(wall,abs(sd))
put(-rr(75,50,10),-20.5); put(rr(35,20,6),-10)
for sx in(-60,60):
    for sy in(-37,37):
        d=np.hypot(XX-sx,YY-sy); put(d-7.5,-8.6); put(d-4.5,-20.5)
    d=np.hypot(XX-sx,YY); put(d-4,-15-(4-np.minimum(d,4))/math.tan(math.radians(59)))
far=wall>.05                       # cells whose centre is more than 0.05 mm from any wall
through=np.zeros(XX.shape,bool)
for sx in(-60,60):
    for sy in(-37,37): through|=np.hypot(XX-sx,YY-sy)<4.55
e=top-D; say("setup 1: too much left (floors, walls +0.05), mm",float(e[far&~through].max()),.01); say("setup 1: cut too deep, mm",float((-e)[far&~through].max()),.01)
say("through holes: highest point left (<= -20)",float(top[through&far].max()+20),0.0); say("deepest tool point above the vice (-24)",float(-24-top.min()),0.0)
bot=np.where(rr(75,50,10)<0,13.0,-99.); 
H2=np.full(XX.shape,13.0); run(sys.argv[1]+"/M01/M01_mounting_plate_OP20.NC",H2,X,Y); say("setup 2: back face height error, mm",float(abs(H2).max()),.01)
say("rapid through material, mm",rap,.01)
print("ALL OK" if not bad else f"{bad} BAD"); sys.exit(bad)
