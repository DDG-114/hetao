"""Derive cloud motion and site features using only two completed IR scans at a time."""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .data import utc_seconds
from .features import finite_or, windows
from .jma_inputs import JapanInputs
from .run import file_hash,save_json
from .satellite import LAT,LON

TILES = np.array([(r,c) for r in (16,36,56) for c in (16,40,64)])
RADIUS = 13
WINDOW = np.outer(np.hanning(2*RADIUS+1),np.hanning(2*RADIUS+1)).astype(np.float32)


def smooth(frame,sigma):
    matched=frame!=255
    w=gaussian_filter(matched.astype(np.float32),sigma)
    val=gaussian_filter(np.where(matched,frame,0).astype(np.float32),sigma)
    return np.divide(val,w,out=np.full_like(val,np.nan),where=w>.12)


def encoded(field):
    return np.where(np.isfinite(field),np.rint(np.clip(field,0,254)),255).astype(np.uint8)


def tile_motion(last,current,hours):
    def patches(a):
        stack=np.stack([a[r-RADIUS:r+RADIUS+1,c-RADIUS:c+RADIUS+1] for r,c in TILES])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            centre=np.nanmean(stack,axis=(1,2),keepdims=True)
        return np.where(np.isfinite(stack),stack-centre,0.).astype(np.float32)
    old,new=patches(last),patches(current)
    phase=np.fft.rfft2(new*WINDOW)*np.conj(np.fft.rfft2(old*WINDOW))
    cross=phase/np.maximum(np.abs(phase)**.5,.00001)
    corr=np.fft.fftshift(np.fft.irfft2(cross,s=WINDOW.shape,axes=(-2,-1)),axes=(-2,-1))
    bound=min(RADIUS-2,max(1,int(np.ceil(4.5*hours))))
    core=corr[:,RADIUS-bound:RADIUS+bound+1,RADIUS-bound:RADIUS+bound+1]
    result=np.full((len(TILES),3),np.nan,dtype=np.float32)
    for i,tile in enumerate(core):
        dy,dx=np.unravel_index(np.argmax(tile),tile.shape)
        dy,dx=int(dy-bound),int(dx-bound)
        y0,y1=max(0,-dy),min(old.shape[1],old.shape[1]-dy)
        x0,x1=max(0,-dx),min(old.shape[2],old.shape[2]-dx)
        a=old[i,y0:y1,x0:x1].ravel()
        b=new[i,y0+dy:y1+dy,x0+dx:x1+dx].ravel()
        if min(np.std(a),np.std(b))<1.8:
            continue
        quality=float(np.corrcoef(a,b)[0,1])
        if quality>.25:
            result[i]=(dy/hours,dx/hours,quality)
    return result


def prepare(source,out):
    with np.load(source) as src:
        if not np.array_equal(src["lat"],LAT) or not np.array_equal(src["lon"],LON):
            raise ValueError("Unexpected regional IR grid")
        times,images=src["scan"],src["image"]
    if not np.all(np.diff(times)>0):
        raise ValueError("IR archive must have distinct chronological scan times")
    raw=np.empty_like(images)
    anomaly=np.empty_like(images)
    wide=np.empty_like(images)
    flow=np.full((len(times),len(TILES),3),np.nan,dtype=np.float32)
    floors=np.full((24,len(LAT),len(LON)),np.nan,dtype=np.float32)
    last_at=np.full(24,-1,dtype=np.int64)
    previous=None
    for i,stamp in enumerate(times):
        field=smooth(images[i],.9)
        raw[i]=encoded(field)
        hour=int(stamp//3600%24)
        delta_days=(stamp-last_at[hour])/86400 if last_at[hour]>=0 else 30.
        old=np.where(np.isfinite(floors[hour]),np.minimum(floors[hour]+2.6*delta_days,215.),33.)
        excess=np.maximum(field-old,0.)
        anomaly[i]=encoded(excess)
        wide[i]=encoded(smooth(anomaly[i],2.6))
        floors[hour]=np.where(np.isfinite(field),np.minimum(old,field),old)
        last_at[hour]=stamp
        if i:
            dt=(stamp-times[i-1])/3600.
            if .65<=dt<=3.3:
                flow[i]=tile_motion(previous,field,dt)
        previous=field
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".part.npz")
    np.savez_compressed(tmp,scan=times,raw=raw,anomaly=anomaly,wide=wide,flow=flow,tiles=TILES,
                        lat=LAT,lon=LON,source_sha256=file_hash(source))
    tmp.replace(out)
    save_json(out.with_name("motion_source.json"),{"source_sha256":file_hash(source),"sha256":file_hash(out),
        "scans":len(times),"tiles":len(TILES),"flow_pairs_with_at_least_one_estimate":int(np.isfinite(flow[:,:,0]).any(axis=1).sum()),
        "map_units":"0..254 increases from warm to cold; 255 missing","velocity_units":"regional grid cells per hour"})


def observed(array):
    return np.where(array==255,np.nan,array.astype(np.float32))


class CloudArchive:
    def __init__(self,file):
        with np.load(file) as d:
            self.times,self.raw,self.anomaly,self.wide,self.flow=d["scan"],d["raw"],d["anomaly"],d["wide"],d["flow"]
            if not np.array_equal(d["tiles"],TILES) or not np.array_equal(d["lat"],LAT) or not np.array_equal(d["lon"],LON):
                raise ValueError("Unexpected IR motion grid")
        if not np.all(np.diff(self.times)>0) or self.raw.shape!=(len(self.times),len(LAT),len(LON)):
            raise ValueError("Inconsistent IR motion archive")

    def frame(self,issue,minutes):
        indexes=np.searchsorted(self.times,issue-minutes*60,side="right")-1
        idx=np.maximum(indexes,0)
        available=(indexes>=0)&(issue-minutes*60-self.times[idx]<=4*3600)
        return idx,available

    def select(self,site):
        ix=np.arange(0,site.cuts[0],2)
        ix=ix[(site.solar[ix,4]>.19)&np.isfinite(site.power[ix])]
        stamps=utc_seconds(site.time)
        # Spatial calibration uses only completed TRAINING pairs. A scan must end within the training prefix.
        # The production predictors below always obey the longer release buffer.
        obs,ok=self.frame(stamps[ix]+site.step,30)
        ok &= stamps[ix]+site.step-(self.times[obs]+30*60)<=3600
        ix,obs=ix[ok],obs[ok]
        y=np.clip(site.power[ix]/site.solar[ix,4],0.,1.5)
        r,c=np.mgrid[4:len(LAT)-4:2,4:len(LON)-4:2]
        rr,cc=r.ravel(),c.ravel()
        vals=-observed(self.anomaly[obs[:,None],rr,cc])
        good=np.isfinite(vals)
        cnt=good.sum(axis=0)
        x=np.where(good,vals-np.nansum(vals,axis=0)/np.maximum(cnt,1),0.)
        yy=np.where(good,y[:,None]-np.sum(np.where(good,y[:,None],0.),axis=0)/np.maximum(cnt,1),0.)
        factor=np.sqrt((x*x).sum(axis=0)*(yy*yy).sum(axis=0))
        score=np.divide((x*yy).sum(axis=0),factor,out=np.full(len(rr),-np.inf),where=(cnt>=100)&(factor>0))
        selected=[]
        for k in np.argsort(-score,kind="stable"):
            if not np.isfinite(score[k]):
                break
            row,col=int(rr[k]),int(cc[k])
            if not selected or (max(abs(row-selected[0][0]),abs(col-selected[0][1]))<=12 and
                            all((row-a)**2+(col-b)**2>=8 for a,b in selected)):
                selected.append([row,col])
            if len(selected)==3:
                return selected
        raise ValueError("Not enough historical paired cloud images and PV observations")

    def features(self,issue,target,cells,delay):
        idx,good=self.frame(issue,delay)
        actual=np.where(good,self.times[idx],-1)
        age=(issue-self.times[idx])/3600.
        elapsed=(target-self.times[idx])/3600.
        features={"ir_age_h":np.where(good,age,np.nan)}
        now,adv=[],[]
        for j,(row,col) in enumerate(cells):
            tile=int(np.argmin(np.sum((TILES-[row,col])**2,axis=1)))
            motion=self.flow[idx,tile]
            dy,dx=motion[:,0],motion[:,1]
            moved=np.isfinite(dx)&(elapsed<=7.)&(elapsed>=0.)
            upstream_y=row-np.where(moved,dy*elapsed,0.)
            upstream_x=col-np.where(moved,dx*elapsed,0.)
            moved &= (upstream_y>=0)&(upstream_y<len(LAT))&(upstream_x>=0)&(upstream_x<len(LON))
            r=np.rint(upstream_y).astype(int).clip(0,len(LAT)-1)
            c=np.rint(upstream_x).astype(int).clip(0,len(LON)-1)
            current=observed(self.anomaly[idx,row,col])*100/254.
            advected=observed(self.wide[idx,r,c])*100/254.
            previous=np.maximum(idx-1,0)
            prefix=f"ir{j}_"
            entries={"excess_k":current,"kelvin":300.-observed(self.raw[idx,row,col])*100/254.,
                     "area_excess_k":observed(self.wide[idx,row,col])*100/254.,
                     "change_k":np.where((idx>0)&(self.times[idx]-self.times[previous]<=3.3*3600),
                         current-observed(self.anomaly[previous,row,col])*100/254.,np.nan),
                     "velocity_y":dy,"velocity_x":dx,"alignment":motion[:,2],
                     "upstream_excess_k":np.where(moved,advected,np.nan)}
            for k,v in entries.items():
                features[prefix+k]=np.where(good,v,np.nan)
            now.append(features[prefix+"excess_k"])
            adv.append(features[prefix+"upstream_excess_k"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            current=np.nanmean(np.column_stack(now),axis=1)
            transport=np.nanmean(np.column_stack(adv),axis=1)
        if ((actual>=0)&(actual+delay*60>issue)).any():
            raise ValueError("Future cloud scan")
        return features,current,transport,actual


class SatelliteInputs(JapanInputs):
    def __init__(self,site,sites,cfs,cfs_cells,airport,jma,jma_cells,cloud,centres,delay):
        super().__init__(site,sites,cfs,cfs_cells,airport,jma,jma_cells)
        self.cloud,self.centres,self.ir_delay=cloud,centres,delay

    def build(self,name,split,mode):
        meta,x,refs=super().build(name,split,mode)
        if not meta.airport_buffer_minutes.eq(60).all():
            raise ValueError("The airport observations must retain their independently frozen 60-minute buffer")
        issue,target,_=windows(self.s,name,split,mode)
        ix,tx=self.unix[issue],self.unix[target]+self.s.step//2
        fields,current,transport,stamp=self.cloud.features(ix,tx,self.centres,self.ir_delay)
        mass=finite_or(transport,current)
        trans=np.clip(1-.83*np.clip(mass/36.,0.,1.)**.85,.15,1.)
        clear=self.clear_panel[target]
        parent=refs.jma_cloud.to_numpy()
        weight=np.where(np.isfinite(mass),np.exp(-np.maximum(0,(tx-ix)/3600-1)/4.5),0.)
        phys=weight*clear*finite_or(trans,1.)+(1-weight)*parent
        refs["ir_cloud"]=np.clip(phys,-.02,1.1)
        fields["ir_transmission"]=trans
        fields["ir_physical"]=refs.ir_cloud
        fields["ir_nwp_gap"]=clear*(trans-x.jma_transmission.to_numpy())
        meta["ir_scan_utc"]=pd.to_datetime(stamp,unit="s",utc=True).where(stamp>=0)
        meta["ir_buffer_minutes"]=self.ir_delay
        return meta,pd.concat([x,pd.DataFrame(fields,index=x.index,dtype=np.float32)],axis=1),refs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    prepare(args.source,args.output)
