"""Direct multisite solar forecasts with the exact GEFCom history lengths from slide 7."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import audit as raw_audit, cfs_model, contest_replay, jma_inputs
from .cfs_model import RegionalForecast
from .contest_replay import contest_sites
from .data import DAY, load_sites, utc_seconds
from .features import windows
from .jma_inputs import JapanForecast, cloud_transmission
from .run import Scoring, choose, file_hash, fingerprint, save_json, save_predictions


CONFIG = {"near":(24, 1), "4h":(48, 4), "d1":(240, 24)}
EPOCHS = (8, 20, 36)


def origins(site, name, split, fit):
    length, horizon = CONFIG[name]
    if fit:
        last = site.cuts[0] - horizon - int(name=="d1")
        issue = np.arange(length, last+1)
        if name=="d1":
            issue = issue[site.time[issue].hour % 3 == 2]
        return issue
    issue, _, _ = windows(site, name, split, "export")
    starts = np.unique(issue)
    if starts.min() < length:
        raise ValueError("History crosses the beginning of the meter")
    return starts


def integer_stamps(values):
    return pd.to_datetime(values, unit="s", utc=True).where(values>=0)


class Sequences:
    def __init__(self, sites, cfs, japan, cells, name, split, fit=False):
        self.sites, self.name = sites, name
        length, horizon = CONFIG[name]
        self.issue = origins(sites[0],name,split,fit)
        if split=="test" and name=="d1":
            horizon = 72
        self.target = self.issue[:,None]+int(name=="d1")+np.arange(horizon)
        prior = self.issue[:,None]+np.arange(-length,0)
        if prior.min()<0 or np.any(prior[:,-1]+1!=self.issue):
            raise ValueError("Power observations exceed the allowed history")
        clock = utc_seconds(sites[0].time)
        expanded = np.broadcast_to(self.issue[:,None],self.target.shape)
        ix = clock[expanded.ravel()]
        target = self.target.ravel()
        tx = clock[target]
        cycle = np.minimum(ix//DAY,tx//DAY)
        row = target-(tx//DAY-cycle)*24
        if np.any(clock[row]//DAY!=cycle) or np.any(cycle*DAY>ix):
            raise ValueError("ECMWF vintage exceeds issue")
        f, h, baseline, ec, cs, js, received = [], [], [], [], [], [], []
        for station, (cf,jp) in zip(sites,cells):
            y = station.power
            e,n,up,_,clear = station.solar.T
            measured = np.column_stack((np.nan_to_num(y), np.isfinite(y),
                np.clip(np.nan_to_num(y)/np.maximum(clear,.075),-.2,1.5),clear,e,n,up))
            h.append(measured[prior])
            original = station.ecmwf[row].copy()
            original[:,2] -= 100000.
            original[:,7] -= 285.
            original /= np.array([.30,.30,6000,100,1,12,12,22,1100,400,1360,.012])
            cdata, trans, ccycle = cfs.lookup(ix,tx+1800,np.take(cfs.fields,cf,axis=2))
            jdata, jcycle, available = japan.lookup(ix,tx+1800,np.take(japan.values,jp,axis=2))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cmean = np.nanmean(trans,axis=1)
                jtrans = cloud_transmission(jdata)
                jmean = np.nanmean(jtrans,axis=1)
                regional = np.column_stack((cmean,np.nanstd(trans,axis=1),np.nanmean(cdata[:,:,2:4],axis=1)/100.,
                    jmean,np.nanstd(jtrans,axis=1),np.nanmean(jdata[:,:,4:7],axis=1)/100.,
                    np.isfinite(cmean),np.isfinite(jmean)))
                ecmwf = np.clip(station.ecmwf[row,8]/np.maximum(station.ecmwf[row,10],25.)/.76,.04,1.20)
                transmission = np.nanmean(np.column_stack((ecmwf,cmean,jmean)),axis=1)
            base = clear[target]*np.where(np.isfinite(transmission),transmission,.78)
            latest = self.issue-1
            last_ratio = np.clip(y[latest]/np.maximum(clear[latest],.085),0.,1.4)
            weight = np.exp(-(target-expanded.ravel())/3.)*.65
            last_ok = np.repeat((clear[latest]>.085)&np.isfinite(last_ratio),horizon)
            base = np.where(last_ok,base*(1-weight)+clear[target]*np.repeat(last_ratio,horizon)*weight,base)
            lead = (target-expanded.ravel())/24.
            phase = 2*np.pi*(np.asarray(station.time.dayofyear)[target]-1)/365.25
            onehot = np.broadcast_to(np.eye(3)[station.zone-1],(len(target),3))
            fields = np.column_stack((station.solar[target],base,onehot,lead,np.sin(phase),np.cos(phase),
                                     original,np.isfinite(original[:,8]),regional))
            f.append(np.nan_to_num(fields,nan=0.,posinf=0.,neginf=0.).clip(-4.,4.))
            baseline.append(base)
            ec.append(np.where(np.isfinite(original[:,8]),cycle*DAY,-1))
            cs.append(ccycle)
            js.append(jcycle)
            received.append(available)
        size = (*self.target.shape,3)
        self.history = np.concatenate(h,axis=2).astype(np.float32)
        self.future = np.stack(f,axis=1).reshape(*size,-1).astype(np.float32)
        self.baseline = np.stack(baseline,axis=1).reshape(size).astype(np.float32)
        self.y = np.stack([s.power[self.target] for s in sites],axis=-1).astype(np.float32)
        if fit and self.target.max()>=sites[0].cuts[0]:
            raise ValueError("Training uses a target after its cutoff")
        self.clocks = [np.stack(a,axis=1).reshape(size) for a in (ec,cs,js,received)]
        if (np.any((self.clocks[1]>=0)&(self.clocks[1]+21600>ix.reshape(*self.target.shape,1))) or
                np.any((self.clocks[2]>=0)&(self.clocks[2]+21600>ix.reshape(*self.target.shape,1))) or
                np.any(self.clocks[3]>ix.reshape(*self.target.shape,1))):
            raise ValueError("Operational weather is newer than the forecast origin")

    def meta(self):
        n,h = self.target.shape
        clock = utc_seconds(self.sites[0].time)
        ix = np.broadcast_to(clock[self.issue,None],(n,h)).ravel()
        tx = clock[self.target.ravel()]
        length = CONFIG[self.name][0]
        months = self.sites[0].time[self.target.ravel()]
        records = []
        for i,site in enumerate(self.sites):
            ec,cs,js,recv = [c[:,:,i].ravel() for c in self.clocks]
            records.append(pd.DataFrame(dict(zone=site.zone,issue_utc=ix,target_start_utc=tx,
                history_start_utc=integer_stamps(ix-length*3600),history_end_utc=ix,weather_cycle_utc=ec,
                regional_cycle_utc=-1,cfs_cycle_utc=integer_stamps(cs),jma_cycle_utc=integer_stamps(js),
                jma_file_available_utc=integer_stamps(recv),step=np.tile(np.arange(1,h+1),n),
                month=months.year*100+months.month,truth=site.power[self.target.ravel()])))
        return pd.concat(records,ignore_index=True)


class SolarNet(nn.Module):
    def __init__(self, histories, fields):
        super().__init__()
        self.in_proj = nn.Conv1d(histories,40,1)
        self.blocks = nn.ModuleList(nn.Conv1d(40,40,3,dilation=d,padding=d) for d in (1,4,12))
        self.context = nn.Sequential(nn.Linear(160,48),nn.SiLU())
        self.decode = nn.Sequential(nn.Linear(48+fields,80),nn.SiLU(),nn.Linear(80,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,h,f):
        x = self.in_proj(h.transpose(1,2))
        for layer in self.blocks:
            x = x+nn.functional.silu(layer(x))
        context = self.context(torch.cat((x[:,:,-1],x[:,:,-4:].mean(2),x[:,:,-24:].mean(2),x.mean(2)),1))
        context = context[:,None,None,:].expand(-1,f.shape[1],f.shape[2],-1)
        delta = self.decode(torch.cat((context,f),dim=-1)).squeeze(-1)
        return (f[...,5]+(.10+f[...,4]) * torch.tanh(delta)).clamp(-.02,1.1)


def flatten(values):
    return values.transpose(2,0,1).reshape(-1)


def infer(model, ds, device):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0,len(ds.issue),192):
            sl = slice(start,start+192)
            h,f = (torch.from_numpy(v[sl]).to(device) for v in (ds.history,ds.future))
            result.append(model(h,f).cpu().numpy())
    return flatten(np.concatenate(result))


def active_steps(meta,name):
    if name=="4h":
        return meta.step==4
    return meta.step<=CONFIG[name][1]


def fit(folder,training,validation,signed,cells,name,device):
    torch.manual_seed(2114)
    rng = np.random.default_rng(2114)
    model = SolarNet(training.history.shape[-1],training.future.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.012)
    h,f,y = (torch.from_numpy(v).to(device) for v in (training.history,training.future,training.y))
    meta = validation.meta()
    score = active_steps(meta,name)
    candidates = {"sky_physics":flatten(validation.baseline)[score]}
    weights = torch.ones((1,y.shape[1],1),device=device)
    if name=="4h":
        weights[:,:3] = .5
    for epoch in range(1,max(EPOCHS)+1):
        if epoch in (19,29):
            for group in opt.param_groups:
                group["lr"] *= .5
        model.train()
        for batch in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/128))):
            index = torch.as_tensor(batch,device=device)
            target = y[index]
            mask = target.isfinite()
            delta = model(h[index],f[index])-torch.nan_to_num(target)
            loss = ((delta.square()*weights+.008*delta.abs())*mask).sum()/mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if epoch in EPOCHS:
            key = f"conv_{epoch:02d}"
            torch.save(model.state_dict(), folder/(key+".pt"))
            candidates[key] = infer(model,validation,device)[score]
    rows = choose(pd.DataFrame(candidates),Scoring(meta[score]),name)
    chosen = rows[0]
    table = folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in rows]).to_csv(table,index=False)
    hashes = {}
    for step in EPOCHS:
        file = folder/f"conv_{step:02d}.pt"
        if file.stem in chosen["weights"]:
            hashes[file.name] = file_hash(file)
        else:
            file.unlink()
    save_json(folder/"frozen.json",{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table),
        "cells":cells,"history_hours":CONFIG[name][0],"training_output_hours":CONFIG[name][1],
        "training_origins":len(training.issue),"last_training_target_end_utc":str(training.sites[0].time[training.target.max()+1]),
        "torch_version":str(torch.__version__),"seed":2114})
    print(folder.parent.name,name,"fit",chosen["candidate"],flush=True)


def compare(path, meta, y, name):
    old = pd.read_csv(path,low_memory=False)
    for key in ("issue_utc","target_start_utc"):
        np.testing.assert_array_equal(utc_seconds(pd.to_datetime(old[key],utc=True,format="mixed")), meta[key])
    for key in ("zone","step"):
        np.testing.assert_array_equal(old[key],meta[key])
    np.testing.assert_allclose(old.observed,meta.truth,atol=2e-7,rtol=0,equal_nan=True)
    mask = active_steps(meta,name)
    score = Scoring(meta[mask])
    return {"matched_rows":len(old),"paired_source_sha256":file_hash(path),"previous":score.metrics(old.prediction[mask]),
            "direct":score.metrics(y[mask])}


def run(a):
    if a.phase=="seal":
        matrix = {}
        for task in range(1,16):
            for name in CONFIG:
                f = a.output/f"gefcom_task_{task:02d}"/name/"frozen.json"
                matrix[str(f.relative_to(a.output))] = file_hash(f)
        save_json(a.output/"selection.json",matrix)
        return
    cfs,japan = RegionalForecast(a.archive),JapanForecast(a.jma)
    matrix = None if a.phase=="fit" else json.loads((a.output/"selection.json").read_text())
    if matrix is not None and len(matrix)!=45:
        raise ValueError("Incomplete sequence selection")
    for task in a.tasks:
        official = a.phase=="official"
        if official:
            sites,truth,contest_clock = contest_sites(a.data,task)
        else:
            sites = load_sites(a.data,"gefcom",task)
            truth = None
        signed = {**fingerprint(argparse.Namespace(data=a.data,dataset="gefcom"),task),
            **{p.name:file_hash(p) for p in (a.archive,a.jma,a.registration,Path(__file__),
                Path(cfs_model.__file__),Path(jma_inputs.__file__),Path(contest_replay.__file__),Path(raw_audit.__file__))}}
        cells = ([[cfs.choose_cells(s).tolist(),japan.selection(s)] for s in sites] if a.phase=="fit" else None)
        for name in CONFIG:
            rel = Path(f"gefcom_task_{task:02d}")/name
            folder = a.output/rel
            folder.mkdir(parents=True,exist_ok=True)
            frozen = folder/"frozen.json"
            if frozen.exists():
                cfg = json.loads(frozen.read_text())
                if (cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(folder/"validation_candidates.csv") or
                        any(file_hash(folder/k)!=v for k,v in cfg["models"].items())):
                    raise ValueError("Sequence source or selection differs")
                if a.phase=="fit":
                    continue
            if a.phase=="fit":
                fit(folder,Sequences(sites,cfs,japan,cells,name,"train",True),Sequences(sites,cfs,japan,cells,name,"val"),
                    signed,cells,name,a.device)
                continue
            if matrix[str(rel/"frozen.json")]!=file_hash(frozen):
                raise ValueError("Sequence choice differs from the 45 frozen validation choices")
            ds = Sequences(sites,cfs,japan,cfg["cells"],name,"test")
            meta = ds.meta()
            y = np.zeros(len(meta))
            for key,weight in cfg["weights"].items():
                if key=="sky_physics":
                    values = flatten(ds.baseline)
                else:
                    model = SolarNet(ds.history.shape[-1],ds.future.shape[-1]).to(a.device)
                    model.load_state_dict(torch.load(folder/(key+".pt"),map_location=a.device,weights_only=True))
                    values = infer(model,ds,a.device)
                y += weight*values
            branch = Path("official_rolling") if official else Path()
            dest = a.output/branch/rel
            dest.mkdir(parents=True,exist_ok=True)
            paired = compare(a.reference/branch/rel/"test_predictions.csv.gz",meta,y,name)
            save_predictions(dest/"test_predictions.csv.gz",meta,y,sites[0],name)
            score = active_steps(meta,name)
            extra = {"solution_sha256":file_hash(truth),"clock_sha256":file_hash(contest_clock)} if official else {}
            save_json(dest/"test.json",{**Scoring(meta[score]).metrics(y[score]),"selection_sha256":file_hash(a.output/"selection.json"),**extra})
            verified = raw_audit.audit(a.output/branch,a.data,"gefcom",task,name,truth_csv=truth)
            if name=="d1":
                frame = pd.read_csv(dest/"test_predictions.csv.gz",low_memory=False)
                one = frame[frame.step<=24]
                if not one.groupby(["zone","issue_utc"]).size().eq(24).all():
                    raise ValueError("Incomplete slide 7 forecast")
                one.to_csv(dest/"slide7_24h.csv.gz",index=False,compression={"method":"gzip","compresslevel":2})
            save_json(dest/"sequence_audit.json",{**paired,"history_hours":CONFIG[name][0],"training_output_hours":CONFIG[name][1],
                "all_inputs_at_issue": True,"origins_per_station":len(ds.issue)})
            print(task,name,a.phase,verified["rmse_accuracy"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","jma","registration","reference","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase",required=True,choices=("fit","seal","test","official"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    opts = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run(opts)
