"""CPU点位分类模型：只使用点周围的颜色与局部明暗，不使用坐标/文件名。"""
from pathlib import Path
import cv2
import numpy as np

LABELS=('background','black','other')
FEATURE_VERSION='rgb-context-multiscale-v1'
FEATURE_COUNT=196


def features(frame,center):
    height,width=frame.shape[:2]
    scale=max(.5,min(width/320,height/240))
    cx,cy=center
    result=[];outer=None
    for base in (2,4,8,12):
        radius=max(1,round(base*scale))
        x,y=round(cx),round(cy)
        patch=frame[max(0,y-radius):min(height,y+radius+1),max(0,x-radius):min(width,x+radius+1)]
        if not patch.size:raise ValueError('Point outside image')
        rgb=patch[:,:,::-1].astype(np.float32)/255
        value=rgb.max(2);chroma=value-rgb.min(2)
        total=rgb.sum(2)+1e-6
        gr=np.clip((rgb[:,:,1]-rgb[:,:,0])/np.maximum(chroma,.025),-1.5,1.5)
        q=(2*rgb[:,:,1]-rgb[:,:,0]-rgb[:,:,2])/total
        valid=(value<.985)&(chroma>=.018)
        channels=np.stack((rgb[:,:,0]/total,rgb[:,:,1]/total,rgb[:,:,2]/total,gr,q),axis=2)
        data=channels[valid] if np.any(valid) else np.zeros((1,5),np.float32)
        result.extend(np.percentile(data,[10,25,50,75,90],axis=0).T.ravel())
        result.extend(np.percentile(np.stack((value,chroma),axis=2).reshape(-1,2),[10,25,50,75,90],axis=0).T.ravel())
        gradient=np.hypot(cv2.Sobel(value,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(value,cv2.CV_32F,0,1,ksize=3))
        result.extend([float(valid.mean()),float((value>=.985).mean()),float((chroma<.018).mean()),
                       float(value.std()),float(gradient.mean()),float(np.percentile(gradient,90))])
        outer=np.stack((value,chroma),axis=2)
    result.extend(cv2.resize(outer,(4,4),interpolation=cv2.INTER_AREA).ravel())
    return np.asarray(result,np.float32)


class PointModel:
    def __init__(self,path=None):
        path=Path(path) if path is not None else Path(__file__).with_name('point_forest.xml')
        storage=cv2.FileStorage(path.read_text(encoding='utf-8'),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
        self.model=cv2.ml.RTrees_create()
        self.model.read(storage.getFirstTopLevelNode());storage.release()
        if self.model.getVarCount()!=FEATURE_COUNT:
            raise ValueError('点位模型与特征代码不匹配，请使用同一个模型包')

    def probabilities(self,frame,centers):
        if not centers:return np.empty((0,len(LABELS)),np.float32)
        matrix=np.array([features(frame,c) for c in centers],np.float32)
        return self.probabilities_features(matrix)

    def probabilities_features(self,matrix):
        votes=self.model.getVotes(matrix,0)
        result=np.zeros((len(matrix),len(LABELS)),np.float32)
        for column,label in enumerate(votes[0].astype(int)):result[:,label]=votes[1:,column]
        return result/np.maximum(result.sum(1,keepdims=True),1)
