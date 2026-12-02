"""Freeze a monotonic low-radiation tail candidate before official Stanford scoring."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from open_solar.data import sun_position, utc_seconds
from open_solar.gefs_risk_inputs import EnsembleWeather, relative_shortwave
from open_solar.run import file_hash

TZ = 'America/Los_Angeles'
CAPACITY = 30.
WEIGHT = .50
GATE_QUANTILE = .10
MIN_GEFS_ENERGY = .80
EXPECTED_METER_SHA = 'b7f39a4a50bf050427be54cc45dc09fb78652593577e27c33f7a26d0302e3157'
EXPECTED_PRIMARY_SHA = '744d271797f4e8c9ff79e3742e12146a0cd881473628e556cf18e48949ff780a'


def json_save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def verified_meter(path, through=None):
    if file_hash(path) != EXPECTED_METER_SHA:
        raise ValueError('Original meter checksum changed')
    raw = pd.read_csv(path, usecols=['Date','Huang_E4102_kW'])
    stamp = pd.to_datetime(raw.Date)
    if through is not None:
        keep = stamp < pd.Timestamp(through)
        raw,stamp = raw.loc[keep].copy(),stamp[keep]
    raw.index = pd.DatetimeIndex(stamp).tz_localize(TZ, ambiguous='NaT', nonexistent='raise')
    raw = raw.loc[raw.index.notna()].sort_index()
    if raw.index.has_duplicates:
        raise ValueError('Duplicated original minute data')
    result = raw.Huang_E4102_kW.resample('15min', closed='left', label='left').agg(['count','mean'])
    return result['mean'].where(result['count'].eq(15))


def score(pred, owner, mask=None):
    observed = owner['observed'].to_numpy(dtype=float)
    valid = np.isfinite(observed)
    if mask is not None:
        valid &= np.asarray(mask)
    error = pred[valid]-observed[valid]
    if not len(error):
        return {'observed':0,'sse_kw2':None,'rmse_kw':None,'rmse_accuracy_pct':None,'mae_accuracy_pct':None}
    rmse = float(np.sqrt(np.mean(error**2)))
    return {'observed':int(len(error)), 'sse_kw2':float(error@error), 'rmse_kw':rmse,
            'rmse_accuracy_pct':100*(1-rmse/CAPACITY),'mae_accuracy_pct':100*(1-float(np.mean(np.abs(error)))/CAPACITY)}


def roof_amplitude(target):
    time = pd.to_datetime(target,unit='s',utc=True).tz_convert(TZ)
    east,north,up,orbit = sun_position(time,900,37.427,-122.174)
    tilt,az = np.deg2rad([22.5,195.])
    incidence = up*np.cos(tilt)+(east*np.sin(az)+north*np.cos(az))*np.sin(tilt)
    return CAPACITY*.92*orbit*np.where(up>0,.12*np.maximum(up,0)+
                                      np.maximum(incidence,0)*np.exp(-.14/np.maximum(up,.03)),0.)


def physical_features(first, archive, buffer_minutes):
    issue = first['issue'].to_numpy(dtype='int64')
    target = first['target'].to_numpy(dtype='int64')
    geometry = roof_amplitude(target)
    weather, receipt = archive.lookup(issue,target+450,buffer_minutes)
    ratio, _ = relative_shortwave(target+450,weather)
    if np.any((receipt>=0)&(receipt+buffer_minutes*60>issue)):
        raise ValueError('A GEFS object crossed the configured receipt deadline')
    frame = pd.DataFrame({'issue':issue,'target':target,'geometry_kw':geometry,'gefs_ratio':ratio,
                          'gefs_latest_receipt_utc':receipt})
    rows = []
    for origin, group in frame.groupby('issue',sort=True):
        if len(group)!=96:
            raise ValueError('Incomplete archived first-day curve')
        roof = group.geometry_kw.to_numpy()
        daylight = roof>=.6
        supported = group.gefs_ratio.notna().to_numpy()
        weight = float(roof[daylight].sum())
        common = roof[daylight&supported]
        if weight <=0:
            raise ValueError('Solar geometry has no daylight')
        coverage = float(common.sum()/weight)
        signal = None
        if coverage>=MIN_GEFS_ENERGY:
            signal = float(np.dot(common,group.gefs_ratio.to_numpy()[daylight&supported])/common.sum())
        rows.append({'issue':int(origin),'day':pd.Timestamp(int(group.target.iloc[0]),unit='s',tz='UTC').tz_convert(TZ).date().isoformat(),
                     'coverage':coverage,'daily_gefs_ratio':signal,'latest_receipt_utc':int(group.gefs_latest_receipt_utc.max())})
    return frame, pd.DataFrame(rows)


def correction(first, archive, frozen, buffer_minutes):
    quarters, days = physical_features(first,archive,buffer_minutes)
    days['triggered'] = days.daily_gefs_ratio.notna() & days.daily_gefs_ratio.le(frozen['gate'])
    prediction = np.full(len(days),np.nan)
    support = days.daily_gefs_ratio.notna()
    prediction[support] = np.interp(days.daily_gefs_ratio[support],frozen['isotonic_x'],frozen['isotonic_y'])
    days['calibrated_ratio'] = prediction
    quarters = quarters.merge(days, on='issue', how='left', validate='many_to_one', sort=False)
    if not np.array_equal(quarters.target,first.target):
        raise ValueError('Correction changed archive row order')
    old = first.prediction.to_numpy(dtype=float)
    active = quarters.triggered.to_numpy() & (quarters.geometry_kw.to_numpy()>0)
    estimate = (1-WEIGHT)*old + WEIGHT*quarters.calibrated_ratio.to_numpy()*quarters.geometry_kw.to_numpy()
    amended = np.where(active,estimate,old)
    np.testing.assert_array_equal(amended[~active],old[~active])
    quarters['corrected_daytime'] = active
    quarters['baseline_kw'] = old
    quarters['candidate_kw'] = amended
    quarters['observed_kw'] = first.observed.to_numpy()
    return amended, days, quarters


def pretest(a, archive, seen, incumbent):
    path = a.output/'freeze.json'
    if path.exists():
        raise FileExistsError(path)
    prior = pd.read_csv(a.training)
    cutoff = int(incumbent['training_last_interval_end_utc'])
    data = prior[prior.end<=cutoff].copy()
    if not (len(data)==366 and data.day.max()=='2019-08-07' and data.end.max()==cutoff):
        raise ValueError('Historical completed-day fit scope changed')
    fit = IsotonicRegression(y_min=0.,y_max=1.10,increasing=True,out_of_bounds='clip')
    fit.fit(data.GEFS_daily_ratio,data.observed_daily_ratio)
    model = {'gate':float(np.quantile(data.GEFS_daily_ratio,GATE_QUANTILE)), 'gate_quantile':GATE_QUANTILE,
             'isotonic_x':fit.X_thresholds_.tolist(),'isotonic_y':fit.y_thresholds_.tolist(),
             'training_days':len(data),'training_first':data.day.min(),'training_last':data.day.max(),
             'max_completed_training_interval_end_utc':str(pd.to_datetime(cutoff,unit='s',utc=True)),
             'daytime_blend_weight':WEIGHT, 'minimum_covered_geometry':MIN_GEFS_ENERGY,
             'publication_buffers_minutes':[0,60],'file_sha256':seen}
    before = pd.read_csv(a.pretest,low_memory=False)
    targets = pd.to_datetime(before.target_start_utc,unit='s',utc=True)
    original = verified_meter(a.meter,'2019-09-13').reindex(targets).to_numpy()
    np.testing.assert_allclose(before.truth*CAPACITY,original,rtol=0,atol=1e-7,equal_nan=True)
    first = before.rename(columns={'issue_utc':'issue','target_start_utc':'target','prediction_kw':'prediction'})
    first['observed'] = original
    if not (len(first)==35*96 and (first.target==first.issue+first.step*900).all()
            and first.observed.notna().all() and first.issue.min()>cutoff):
        raise ValueError('Archived validation timing or coverage changed')
    amended,days,rows = correction(first,archive,model,0)
    baseline = score(first.prediction.to_numpy(),first)
    exact = score(amended,first)
    by_month=[]
    quarters=rows.merge(first[['issue','target']],on=['issue','target'],validate='one_to_one')
    for m,group in quarters.groupby(quarters.day.str[:7]):
        mask=rows.day.str.startswith(m)
        by_month.append({'month':m,'eligible_days':int(group.issue.nunique()),'triggered_days':int(group.loc[group.triggered,'issue'].nunique()),
                         'incumbent':score(first.prediction.to_numpy(),first,mask),'candidate':score(amended,first,mask)})
    checks = {'first_issue_utc':str(pd.to_datetime(first.issue.min(),unit='s',utc=True)),
              'last_issue_utc':str(pd.to_datetime(first.issue.max(),unit='s',utc=True)),
              'first_target_utc':str(targets.min()),'last_target_end_utc':str(targets.max()+pd.Timedelta(minutes=15)),
              'first_day':days.day.min(),'last_day':days.day.max(),'eligible_days':int(support_count(days)),
              'total_issues':len(days),'gate_triggers':int(days.triggered.sum()),'minimum_daily_GEFS_ratio':float(days.daily_gefs_ratio.min()),
              'original':baseline,'candidate':exact,'monthly':by_month,
              'replay_allowed':bool(not days.triggered.any() or exact['sse_kw2']<=baseline['sse_kw2']+1e-8)}
    days.to_csv(a.output/'pretest_days.csv',index=False)
    json_save(a.output/'pretest_receipt.json',checks)
    if checks['replay_allowed']:
        model['pretest_receipt_sha256']=file_hash(a.output/'pretest_receipt.json')
        json_save(path,model)
    print(json.dumps({'gate':model['gate'],'pretest':checks},indent=2))


def support_count(days):
    return days.daily_gefs_ratio.notna().sum()


def check_original(path,meter):
    frame=pd.read_csv(path,low_memory=False)
    stamps = {key:pd.to_datetime(frame[key],utc=True,format='mixed') for key in
              ('issue_utc','target_start_utc','target_end_utc','history_end_utc','gefs_original_receipt_utc','ndfd_available_utc','discussion_issued_utc')}
    archive_expected=stamps['issue_utc']+pd.to_timedelta(frame.step*15,unit='min')
    if not (stamps['target_start_utc'].eq(archive_expected).all()
            and stamps['target_end_utc'].eq(archive_expected+pd.Timedelta(minutes=15)).all()
            and frame.groupby(['zone','issue_utc']).size().eq(288).all()
            and not frame.duplicated(['zone','issue_utc','step']).any()
            and frame.capacity.eq(CAPACITY).all()
            and np.array_equal(frame.scored,frame.step.le(96))
            and np.isfinite(frame.prediction).all()
            and stamps['issue_utc'].dt.tz_convert(TZ).dt.strftime('%H:%M').eq('23:45').all()):
        raise ValueError('Frozen product chronology, mask or dimensions changed')
    for key,lag in (('history_end_utc',0),('gefs_original_receipt_utc',0),('ndfd_available_utc',30),('discussion_issued_utc',30)):
        if (stamps[key]+pd.Timedelta(minutes=lag)>stamps['issue_utc']).any():
            raise ValueError(f'{key} violated the archived cutoff')
    observed = meter.reindex(stamps['target_start_utc']).to_numpy()
    np.testing.assert_allclose(frame.observed,observed,rtol=0,atol=1e-7,equal_nan=True)
    timestamps = pd.DataFrame({'issue':utc_seconds(stamps['issue_utc']), 'target':utc_seconds(stamps['target_start_utc'])})
    return frame, timestamps, observed


def official(a, archive, model, buffer_minutes):
    meter = verified_meter(a.meter)
    folder = a.output / ('primary' if buffer_minutes==0 else 'delay60')
    folder.mkdir(exist_ok=True)
    path = a.baseline if buffer_minutes==0 else a.delayed
    raw, stamps, observed = check_original(path,meter)
    if buffer_minutes and ((pd.to_datetime(raw.gefs_original_receipt_utc,utc=True,format='mixed')
                            +pd.Timedelta(minutes=60))>pd.to_datetime(raw.issue_utc,utc=True,format='mixed')).any():
        raise ValueError('Delayed incumbent receipt arrives after cutoff')
    if buffer_minutes==0 and file_hash(path)!=EXPECTED_PRIMARY_SHA:
        raise ValueError('Primary incumbent artifact changed')
    use = raw.scored.to_numpy(dtype=bool)
    part = pd.concat([raw.loc[use,['prediction','observed']].reset_index(drop=True),stamps.loc[use].reset_index(drop=True)],axis=1)
    part['observed'] = observed[use]
    candidate,days,rows = correction(part,archive,model,buffer_minutes)
    full = raw.copy()
    full.loc[use,'prediction'] = candidate
    np.testing.assert_array_equal(full.loc[~use,'prediction'],raw.loc[~use,'prediction'])
    month = days.set_index('issue').day.str[:7]
    full_month = part.issue.map(month)
    monthly=[]
    for month in sorted(full_month.unique()):
        mask = full_month.eq(month).to_numpy()
        d = days[days.day.str.startswith(month)]
        m = rows.day.str.startswith(month)
        monthly.append({'month':month,'total_quarters':int(mask.sum()),'total_issues':len(d),
                        'eligible_issues':int(support_count(d)),'gate_triggers':int(d.triggered.sum()),
                        'gate_triggers_with_observed':int(rows.loc[m&rows.triggered&rows.observed_kw.notna(),'issue'].nunique()),
                        'changed_rows':int((rows.loc[m,'candidate_kw']!=rows.loc[m,'baseline_kw']).sum()),
                        'source_fallback_issues':int(d.daily_gefs_ratio.isna().sum()),
                        'baseline':score(part.prediction.to_numpy(),part,mask),'candidate':score(candidate,part,mask)})
    full.to_csv(folder/'test_predictions.csv.gz',index=False)
    days.to_csv(folder/'trigger_days.csv',index=False)
    rows.to_csv(folder/'first_quarter_receipt.csv.gz',index=False)
    # Re-read rounded serialization and enforce preserved schema and paired row order.
    verify = pd.read_csv(folder/'test_predictions.csv.gz',low_memory=False)
    if not verify.drop(columns=['prediction']).equals(raw.drop(columns=['prediction'])):
        raise ValueError('An original non-prediction column changed in serialization')
    np.testing.assert_allclose(verify.prediction,full.prediction,rtol=0,atol=1e-12)
    out = {'buffer_minutes':buffer_minutes,'source_predictions_sha256':file_hash(path),
           'output_predictions_sha256':file_hash(folder/'test_predictions.csv.gz'),
           'trigger_days_sha256':file_hash(folder/'trigger_days.csv'),
           'first_quarter_receipt_sha256':file_hash(folder/'first_quarter_receipt.csv.gz'),
           'frozen_model_sha256':file_hash(a.output/'freeze.json'),'product_rows':len(full),
           'outputs_per_issue':288,'verified_original_meter_rows':int(np.count_nonzero(np.isfinite(observed))),
           'original_mask_and_rows_preserved':True,'all_fallback_rows_unchanged':True,'monthly':monthly}
    json_save(folder/'official_receipt.json',out)
    print(json.dumps(out,indent=2))
    return full,days,rows


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['pretest','official'],required=True)
    for name in ('training','training-receipt','incumbent-freeze','gefs','gefs-source','meter','pretest','baseline','delayed','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    incumbent=json.loads(a.incumbent_freeze.read_text())
    training=json.loads(a.training_receipt.read_text())
    seen={key:file_hash(getattr(a,key)) for key in ('training','training_receipt','incumbent_freeze','gefs','gefs_source','meter','pretest')}
    seen['script']=file_hash(Path(__file__))
    if (seen['gefs']!=incumbent['inputs']['gefs_weather']
            or seen['gefs']!=training['data_sha256']['gefs_npz']
            or seen['gefs_source']!=training['data_sha256']['gefs_source']
            or seen['gefs']!=json.loads(a.gefs_source.read_text())['sha256']
            or seen['meter']!=training['meter_sha256']['2019_pv_raw.csv']):
        raise ValueError('Candidate archives changed after development')
    archive=EnsembleWeather(a.gefs)
    if a.phase=='pretest':
        pretest(a,archive,seen,incumbent)
        return
    model=json.loads((a.output/'freeze.json').read_text())
    if (model['file_sha256']!=seen
            or model['pretest_receipt_sha256']!=file_hash(a.output/'pretest_receipt.json')
            or not json.loads((a.output/'pretest_receipt.json').read_text())['replay_allowed']):
        raise ValueError('Original training, audit or code changed since pretest gate')
    primary,days,rows=official(a,archive,model,0)
    delayed,later_days,later_rows=official(a,archive,model,60)
    assert np.array_equal(primary.issue_utc,delayed.issue_utc)
    assert np.array_equal(primary.target_start_utc,delayed.target_start_utc)
    sensitivity = {'different_trigger_days':int((days.triggered!=later_days.triggered).sum()),
                   'different_prediction_rows':int(np.count_nonzero(primary.prediction!=delayed.prediction)),
                   'max_abs_prediction_difference_kw':float(np.max(np.abs(primary.prediction-delayed.prediction))),
                   'numeric_training_unchanged':True}
    json_save(a.output/'delay_sensitivity.json',sensitivity)
    print(json.dumps(sensitivity))


if __name__=='__main__':
    main()
