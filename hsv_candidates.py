"""HSV白灯带二维断点定位 + 归一化RGB辨色；不依赖纵向灯带姿态。"""
import cv2
import numpy as np


def classify_color(frame,box,region_mask=None):
 x,y,w,h=map(int,box);H,W=frame.shape[:2]
 x=max(0,x);y=max(0,y);p=frame[y:min(H,y+h),x:min(W,x+w)]
 unknown=dict(label='unknown',quality=0.,reason='insufficient_color_pixels')
 if p.size==0:return unknown
 hh,ww=p.shape[:2];yy,xx=np.indices((hh,ww));inner=((xx-(ww-1)/2)/max(1,.42*ww))**2+((yy-(hh-1)/2)/max(1,.42*hh))**2<=1
 if region_mask is not None:inner &= region_mask[y:y+hh,x:x+ww]>0
 top=p.max(2);spread=top.astype(float)-p.min(2)
 yellow=(p[:,:,2]>150)&(p[:,:,1]>150)&(p[:,:,0]<100)
 valid=inner&(top<250)&(spread>=6)&~yellow
 count=int(valid.sum());coverage=count/max(1,int(inner.sum()))
 if count<4 or coverage<.15:return dict(**unknown,valid_pixels=count,usable_fraction=coverage)
 b,g,r=p[valid].astype(float).T
 chroma=np.maximum(np.maximum(b,np.maximum(g,r))-np.minimum(b,np.minimum(g,r)),1)
 gr=(g-r)/chroma
 median=float(np.median(gr));black_share=float(np.mean(gr>=.45));other_share=float(np.mean(gr<=.30))
 if median>=.45 and black_share>=.60:label,reason='black','rgb_black_evidence'
 elif median<=.30 and other_share>=.60:label,reason='other','rgb_other_evidence'
 else:label,reason='unknown','rgb_color_conflict'
 quality=float(coverage*min(1,float(np.median(chroma))/15))
 return dict(label=label,quality=quality,reason=reason,rgb_gr=median,black_share=black_share,other_share=other_share,valid_pixels=count,usable_fraction=coverage)


class DiscDetector:
 def __init__(self):self.diagnostics=[];self.decisions={};self.new_detection=False
 def find_candidates(self,frame,track=None):
  self.decisions={};self.diagnostics=[]
  H,W=frame.shape[:2];scale=min(W/320,H/240)
  hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
  mask=cv2.inRange(hsv,(0,0,245),(179,60,255))
  n,lab,stats,centers=cv2.connectedComponentsWithStats(mask)
  segments=[]
  for cid in range(1,n):
   area=int(stats[cid,4])
   if area<max(15,20*scale*scale):continue
   ys,xs=np.nonzero(lab==cid);points=np.c_[xs,ys].astype(float)
   center=points.mean(0);cov=np.cov(points-center,rowvar=False);val,vec=np.linalg.eigh(cov);axis=vec[:,np.argmax(val)]
   if axis[1]<0:axis=-axis
   normal=np.array([-axis[1],axis[0]]);t=(points-center)@axis;v=(points-center)@normal
   length=float(t.max()-t.min());width=max(2.,min(float(np.percentile(v,95)-np.percentile(v,5)),1.5*area/max(length,1)))
   if length<max(7*scale,2.3*width):continue
   contours,_=cv2.findContours(np.uint8(lab==cid),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
   boundary=max(contours,key=len)[:,0,:].astype(float)
   if len(boundary)>200:boundary=boundary[np.linspace(0,len(boundary)-1,200).astype(int)]
   segments.append(dict(id=cid,points=points,boundary=boundary,center=center,axis=axis,normal=normal,length=length,width=width))
  proposals=[]
  for i,a in enumerate(segments):
   for other in segments[i+1:]:
    for use_local in [False,True]:
     a=segments[i];b=other
     context_width=min(a['width'],b['width'])
     # 按两片亮段最近的端部估计局部方向，避免整条弯曲亮段的PCA方向误导断点。
     delta=a['boundary'][:,None,:]-b['boundary'][None,:,:]
     near_a,near_b=np.unravel_index(np.argmin(np.sum(delta*delta,axis=2)),delta.shape[:2])
     if np.linalg.norm(delta[near_a,near_b])>max(40*scale,3*min(a['width'],b['width'])):continue
     if use_local:
      local_segments=[]
      for seg,tip in [(a,a['boundary'][near_a]),(b,b['boundary'][near_b])]:
       points=seg['points'][np.linalg.norm(seg['points']-tip,axis=1)<=max(12*scale,2.5*seg['width'])]
       if len(points)<8:break
       center=points.mean(0);val,vec=np.linalg.eigh(np.cov(points-center,rowvar=False));axis=vec[:,np.argmax(val)]
       normal=np.array([-axis[1],axis[0]]);side=(points-center)@normal
       width=max(2.,float(np.percentile(side,95)-np.percentile(side,5)))
       local_segments.append(dict(seg,points=points,center=center,axis=axis,normal=normal,width=width))
      if len(local_segments)!=2:continue
      a,b=local_segments
     ax=a['axis'];bx=b['axis']
     if np.dot(ax,bx)<0:bx=-bx
     if abs(float(np.dot(ax,bx)))<.90:continue
     axis=ax+bx;axis/=np.linalg.norm(axis);normal=np.array([-axis[1],axis[0]])
     # 长段端点附近可能弯曲，只有相向、近共线的亮段形成断点。
     if np.dot(b['center']-a['center'],axis)<0:a0,b0=b,a
     else:a0,b0=a,b
     pa=a0['points'];pb=b0['points'];ta=pa@axis;tb=pb@axis
     end=float(ta.max());start=float(tb.min());gap=start-end
     width=min(a0['width'],b0['width'])
     if not max(1.2*scale,.12*width)<=gap<=min(40*scale,3.0*width):continue
     ea=pa[ta>=end-max(2*scale,.4*width)];eb=pb[tb<=start+max(2*scale,.4*width)]
     va=float(np.median(ea@normal));vb=float(np.median(eb@normal))
     if abs(va-vb)>max(3*scale,.65*width):continue
     if max(a0['width'],b0['width'])>2.8*width:continue
     center=axis*((start+end)/2)+normal*((va+vb)/2)
     # 两端都应有横跨灯芯的白亮支撑，不能只用两个白边尖端连接背景。
     ns=np.linspace(-.35*width,.35*width,7)
     supports=[]
     for sign in [-1,1]:
      ts=sign*(gap/2+np.linspace(.2*width,1.2*width,7))
      grid=center[None,None,:]+ts[:,None,None]*axis+ns[None,:,None]*normal
      samples=cv2.remap(mask,grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32),cv2.INTER_NEAREST)
      supports.append(float(np.max(np.mean(samples>0,axis=1))))
     if min(supports)<.55:continue
     # 缺口处若仍有明显白色通路，更像亮带边缘/局部弯曲而非横向遮挡。
     ns=np.linspace(-.8*max(width,context_width),.8*max(width,context_width),21);ts=np.linspace(-.25*gap,.25*gap,3)
     grid=center[None,None,:]+ts[:,None,None]*axis+ns[None,:,None]*normal
     through=cv2.remap(mask,grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32),cv2.INTER_NEAREST)
     if np.max(np.mean(through>0,axis=1))>.10:continue
     # 用有方向的灯芯区域辨色，避开候选外侧的蓝色背景。
     half_t=max(2*scale,gap*.55);half_n=max(2*scale,width*.42)
     corners=np.array([center+u*axis*half_t+v*normal*half_n for u,v in [(-1,-1),(-1,1),(1,1),(1,-1)]])
     left=max(0,int(np.floor(corners[:,0].min())));right=min(W,int(np.ceil(corners[:,0].max()))+1)
     top=max(0,int(np.floor(corners[:,1].min())));bottom=min(H,int(np.ceil(corners[:,1].max()))+1)
     if right-left<2 or bottom-top<2:continue
     box=(left,top,right-left,bottom-top)
     region=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(region,np.round(corners).astype(np.int32),255)
     # 断点必须有实际亮暗差，不把阈值抖动产生的白色间隙当作遮挡。
     yy,xx=np.nonzero(region);values=hsv[yy,xx,2]
     dark_drop=255-float(np.percentile(values,40)) if len(values) else 0
     if dark_drop<6:continue
     result=classify_color(frame,box,region)
     result.update(box=box,center=center.tolist(),gap=float(gap),lamp_width=float(width),angle_deg=float(np.degrees(np.arctan2(axis[1],axis[0]))),dark_drop=dark_drop)
     if any(np.linalg.norm(center-np.array(r['center']))<max(3*scale,width*.6) for r in proposals):continue
     proposals.append(result)
  # 油点外围仍有白色高光连通时，断点表现为灯带内部孔洞。
  contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
  if hierarchy is not None:
   segment_by_id={s['id']:s for s in segments}
   for ci,contour in enumerate(contours):
    parent=int(hierarchy[0,ci,3])
    if parent<0 or cv2.contourArea(contour)<max(6,6*scale*scale):continue
    anchor=contours[parent][0,0];cid=int(lab[anchor[1],anchor[0]])
    if cid not in segment_by_id:continue
    seg=segment_by_id[cid];x,y,w,h=cv2.boundingRect(contour);center=np.array([x+(w-1)/2,y+(h-1)/2])
    # 长灯带可能弯曲；孔洞方向和灯芯宽度必须在局部估计。
    nearby=seg['points'][np.linalg.norm(seg['points']-center,axis=1)<=max(12*scale,3*seg['width'])]
    if len(nearby)<12:continue
    local_center=nearby.mean(0);eigenvalue,eigenvector=np.linalg.eigh(np.cov(nearby-local_center,rowvar=False))
    local_axis=eigenvector[:,np.argmax(eigenvalue)];local_normal=np.array([-local_axis[1],local_axis[0]])
    side=(nearby-local_center)@local_normal
    local_width=max(2.,float(np.percentile(side,95)-np.percentile(side,5)))
    seg=dict(seg,axis=local_axis,normal=local_normal,width=local_width,center=local_center)
    contour_points=contour[:,0,:].astype(float)
    transverse=contour_points@seg['normal']
    # 孔洞必须横跨灯芯的实质宽度；排除亮带内部细小噪声孔。
    if np.ptp(transverse)<.60*seg['width'] or cv2.contourArea(contour)<.15*seg['width']**2:continue
    if abs(float((center-seg['center'])@seg['normal']))>max(3*scale,.65*seg['width']):continue
    if max(w,h)>max(12*scale,4*seg['width']):continue
    if any(np.linalg.norm(center-np.array(r['center']))<max(3*scale,seg['width']*.6) for r in proposals):continue
    region=np.zeros((H,W),np.uint8);cv2.drawContours(region,[contour],-1,255,-1)
    result=classify_color(frame,(x,y,w,h),region)
    result.update(box=(x,y,w,h),center=center.tolist(),gap=float(min(w,h)),lamp_width=float(seg['width']),
                  angle_deg=float(np.degrees(np.arctan2(seg['axis'][1],seg['axis'][0]))),geometry='enclosed_gap')
    proposals.append(result)
  proposals.sort(key=lambda r:r['center'][1])
  for result in proposals:self.decisions[tuple(result['box'])]={k:v for k,v in result.items() if k!='box'}
  self.diagnostics=[dict(stage='classified' if proposals else 'no_bounded_gap' if segments else 'no_lamp_segments',segments=len(segments),candidates=proposals)]
  return [tuple(r['box']) for r in proposals]
