"""HSV白灯带的多方向闭合差分，补充原几何定位器漏掉的小断点。"""
import cv2
import numpy as np


def hsv_gap_candidates(frame):
    height,width=frame.shape[:2];scale=min(width/320,height/240)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    white=cv2.inRange(hsv,(0,0,245),(179,60,255))
    added=np.zeros_like(white)
    for base in (7,15,25):
        size=max(3,round(base*scale))|1
        middle=size//2
        for angle in range(0,180,30):
            radians=np.radians(angle);dx=int(round(middle*np.cos(radians)));dy=int(round(middle*np.sin(radians)))
            kernel=np.zeros((size,size),np.uint8)
            cv2.line(kernel,(middle-dx,middle-dy),(middle+dx,middle+dy),1,1)
            closed=cv2.morphologyEx(white,cv2.MORPH_CLOSE,kernel)
            added|=cv2.subtract(closed,white)
    # 只在白亮段之间、没有完全剪切、饱和度未达到水背景水平的像素上找种子。
    added[(hsv[:,:,2]>250)|(hsv[:,:,1]>130)]=0
    number,labels,stats,centroids=cv2.connectedComponentsWithStats(added)
    candidates=[]
    for cid in range(1,number):
        x,y,w,h,area=map(int,stats[cid])
        if area<max(3,3*scale*scale) or area>500*scale*scale:continue
        if max(w,h)>max(12,40*scale):continue
        if x==0 or y==0 or x+w>=width or y+h>=height:continue
        center=centroids[cid]
        # 闭合差分也会生成灯带侧缘细条。必须先证明确实切断灯芯，
        # 避免让分类器用邻近真实圆片的上下文为侧缘碎片背书。
        radius=round(max(10*scale,1.8*max(w,h)))
        left,top=max(0,round(center[0])-radius),max(0,round(center[1])-radius)
        right,bottom=min(width,round(center[0])+radius+1),min(height,round(center[1])+radius+1)
        yy,xx=np.nonzero(white[top:bottom,left:right])
        if len(xx)<12:continue
        points=np.c_[xx+left,yy+top].astype(float)
        origin=points.mean(0);eigenvalues,eigenvectors=np.linalg.eigh(np.cov(points-origin,rowvar=False))
        if eigenvalues[-1]<2*max(eigenvalues[0],.1):continue
        axis=eigenvectors[:,-1];normal=np.array([-axis[1],axis[0]])
        side=(points-origin)@normal
        lamp_width=max(2.,float(np.percentile(side,90)-np.percentile(side,10)))
        if abs(float((center-origin)@normal))>.55*lamp_width:continue
        gap_span=abs(axis[0])*w+abs(axis[1])*h
        ns=np.linspace(-.65*lamp_width,.65*lamp_width,15)
        ts=np.linspace(-.2*gap_span,.2*gap_span,3)
        grid=center[None,None,:]+ts[:,None,None]*axis+ns[None,:,None]*normal
        through=cv2.remap(white,grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32),cv2.INTER_NEAREST)
        if np.max(np.mean(through>0,axis=1))>.45:continue
        supported=[]
        for sign in (-1,1):
            ts=sign*(gap_span/2+np.linspace(.2*lamp_width,1.2*lamp_width,5))
            grid=center[None,None,:]+ts[:,None,None]*axis+np.linspace(-.25*lamp_width,.25*lamp_width,5)[None,:,None]*normal
            support=cv2.remap(white,grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32),cv2.INTER_NEAREST)
            supported.append(float(np.max(np.mean(support>0,axis=1))))
        if min(supported)<.6:continue
        candidates.append(dict(box=(x,y,w,h),center=center.tolist(),source='hsv_close_gap'))
    return candidates
