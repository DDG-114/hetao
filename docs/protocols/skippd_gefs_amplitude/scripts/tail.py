"""Prospective development-only calibration of the lower GEFS radiation tail."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from open_solar import coastal_flux, coastal_model, coastal_weather
from open_solar.data import sun_position, utc_seconds
from open_solar.gefs_risk_inputs import EnsembleWeather, relative_shortwave
from open_solar.run import file_hash

TZ = 'America/Los_Angeles'
START = '2018-08-01'
AFTER = '2019-08-09'
FOLDS = (('Jan-Feb', '2019-01-01', '2019-03-01'), ('Mar-Apr', '2019-03-01', '2019-05-01'),
         ('May-Jun', '2019-05-01', '2019-07-01'), ('Jul-Aug08', '2019-07-01', AFTER))
CAPACITY = 30.
MIN_GEFS_ENERGY_COVERAGE = .80
TAIL = .10
WEIGHT = .50
MODES = ('hrrr_physics', 'tail_isotonic_half', 'tail_unfitted_gefs_half')


def raw_meter(pv):
    quarters, digests = [], {}
    for year in (2018, 2019):
        source = pv / f'{year}_pv_raw.csv'
        digests[source.name] = file_hash(source)
        raw = pd.read_csv(source, usecols=['Date', 'Huang_E4102_kW'])
        stamp = pd.to_datetime(raw.Date)
        # Explicitly limit the analysis to development dates before localizing/aggregating.
        keep = (stamp >= pd.Timestamp(START)) & (stamp < pd.Timestamp(AFTER))
        raw = raw.loc[keep, ['Huang_E4102_kW']].copy()
        raw.index = pd.DatetimeIndex(stamp[keep]).tz_localize(TZ, ambiguous='NaT', nonexistent='raise')
        raw = raw.loc[raw.index.notna()].sort_index()
        if raw.index.has_duplicates:
            raise ValueError('Duplicate minute meter timestamps')
        observed = raw.Huang_E4102_kW.resample('15min', closed='left', label='left').agg(['count', 'mean'])
        quarters.append(observed['mean'].where(observed['count'].eq(15)))
    return pd.concat(quarters), digests


def published_weather(gefs_folder, coast_folder, flux_folder, quarter):
    path = gefs_folder / 'stanford_gefs_front.npz'
    meta = gefs_folder / 'source.json'
    gefs = EnsembleWeather(path)
    if file_hash(path) != json.loads(meta.read_text())['sha256']:
        raise ValueError('GEFS array differs from source receipt')
    coast = coastal_weather.CoastalArchive(coast_folder)
    coastal_flux.attach(coast, flux_folder)
    clock = pd.date_range(START, AFTER, freq='15min', inclusive='left', tz=TZ)
    issue = utc_seconds(clock.normalize()) - 900
    target = utc_seconds(clock)
    if (target < issue + 900).any():
        raise ValueError('Incorrect issue and target front edge')
    east, north, up, orbit = sun_position(clock, 900, 37.427, -122.174)
    tilt, az = np.deg2rad([22.5, 195.])
    incident = up*np.cos(tilt) + (east*np.sin(az) + north*np.cos(az))*np.sin(tilt)
    roof = .92*orbit*np.where(up>0, .12*np.maximum(up,0) +
                              np.maximum(incident,0)*np.exp(-.14/np.maximum(up,.03)), 0.)
    geometry = pd.DataFrame({'solar_east': east, 'solar_north': north, 'solar_up': up,
                             'roof_amplitude': roof, 'physics': np.full(len(clock), np.nan)})
    physics, hrrr00, hrrr18 = coastal_model.fields(coast, issue, target, geometry, 4)
    weather, receipt = gefs.lookup(issue, target + 450, 0)
    relative, _ = relative_shortwave(target + 450, weather)
    if np.any((receipt>=0) & (receipt>issue)):
        raise ValueError('GEFS source crosses issue')
    if any(np.any((value>=0) & (value+4*3600>issue)) for value in (hrrr00,hrrr18)):
        raise ValueError('HRRR cycle crosses its 4h delay')
    hrrr = physics.coastal_physics.to_numpy(dtype=float) * CAPACITY
    hrrr[roof == 0] = 0.
    return pd.DataFrame({'day':clock.strftime('%Y-%m-%d'), 'issue':issue, 'target':target, 'end':target+900,
                         'obs':quarter.reindex(clock).to_numpy(), 'roof_kw':roof*CAPACITY, 'baseline_kw':hrrr,
                         'gefs_ratio':relative, 'gefs_receipt':receipt, 'hrrr00':hrrr00, 'hrrr18':hrrr18}), {
        'gefs_npz':file_hash(path), 'gefs_source':file_hash(meta),
        'hrrr_npz':file_hash(coast_folder/'stanford_coastal.npz'), 'hrrr_source':file_hash(coast_folder/'source.json'),
        'native_hrrr_flux':file_hash(flux_folder/'stanford_coastal_flux.npz'),
        'native_hrrr_source':file_hash(flux_folder/'source.json')}


def complete_days(frame):
    daily = []
    exclusion = Counter()
    for which, rows in frame.groupby('day', sort=True):
        if len(rows) != 96:
            exclusion['non_96_interval_local_day'] += 1
            continue
        if not rows.obs.notna().all():
            exclusion['missing_any_original_minute'] += 1
            continue
        roof = rows.roof_kw.to_numpy()
        daylight = roof >= .6
        covered = rows.gefs_ratio.notna().to_numpy()
        fraction = float(roof[daylight & covered].sum()/roof[daylight].sum())
        if fraction < MIN_GEFS_ENERGY_COVERAGE:
            exclusion['gefs_less_than_80_percent_roof_energy'] += 1
            continue
        if not rows.baseline_kw.notna().all():
            exclusion['hrrr_physics_incomplete'] += 1
            continue
        weighted_gefs = float((rows.gefs_ratio.to_numpy()[daylight & covered] * roof[daylight & covered]).sum() /
                              roof[daylight & covered].sum())
        actual_ratio = float(rows.obs.to_numpy()[daylight].sum()/roof[daylight].sum())
        daily.append({'day':which, 'issue':int(rows.issue.iloc[0]), 'end':int(rows.end.iloc[-1]),
                      'GEFS_daily_ratio':weighted_gefs, 'observed_daily_ratio':actual_ratio,
                      'GEFS_energy_coverage':fraction})
    return pd.DataFrame(daily), dict(exclusion)


def stats(frame, pred):
    if frame.empty:
        return {'days':0, 'n':0}
    err=frame[pred].to_numpy()-frame.obs.to_numpy()
    return {'days':int(frame.day.nunique()), 'n':int(len(frame)), 'sse_kw2':float(err@err),
            'mae_kw':float(np.mean(np.abs(err))), 'rmse_kw':float(np.sqrt(np.mean(err**2))),
            'accuracy_pct_cap30':float(100-100*np.sqrt(np.mean(err**2))/CAPACITY)}


def replay(frame, daily):
    info, predictions, day_scores = [], [], []
    for tag, start, stop in FOLDS:
        issue = int((pd.Timestamp(start, tz=TZ) - pd.Timedelta(minutes=15)).timestamp())
        train = daily[(daily.day<start) & (daily.end<=issue)]
        valid = daily[daily.day.between(start, stop, inclusive='left')].copy()
        if len(train)<30 or not len(valid) or train.end.max()>valid.issue.min():
            raise ValueError(f'Invalid fold data or timing {tag}')
        model = IsotonicRegression(increasing=True, out_of_bounds='clip', y_min=0., y_max=1.10)
        model.fit(train.GEFS_daily_ratio, train.observed_daily_ratio)
        cutoff = float(np.quantile(train.GEFS_daily_ratio, TAIL))
        valid['calibrated_ratio'] = model.predict(valid.GEFS_daily_ratio)
        valid['tail'] = valid.GEFS_daily_ratio.le(cutoff)
        valid['outside_training_min'] = valid.GEFS_daily_ratio.lt(train.GEFS_daily_ratio.min())
        valid['fold'] = tag
        paired = frame.merge(valid.drop(columns=['end']), on=['day','issue'], how='inner', validate='many_to_one')
        if len(paired) != len(valid)*96:
            raise ValueError('Invalid fold matched quarter count')
        paired['hrrr_physics'] = paired.baseline_kw
        for key, ratio in (('tail_isotonic_half','calibrated_ratio'),('tail_unfitted_gefs_half','GEFS_daily_ratio')):
            paired[key] = np.where(paired['tail'].to_numpy(),
                                   (1-WEIGHT)*paired.baseline_kw + WEIGHT*paired.roof_kw*paired[ratio],
                                   paired.baseline_kw)
            assert np.array_equal(paired.loc[~paired['tail'],key],paired.loc[~paired['tail'],'hrrr_physics'])
        rows=[]
        for which, group in paired.groupby('day',sort=True):
            record = {'fold':tag, 'day':which,'tail':bool(group['tail'].iloc[0]),
                      'GEFS_daily_ratio':float(group.GEFS_daily_ratio.iloc[0]),
                      'calibrated_ratio':float(group.calibrated_ratio.iloc[0]),
                      'observed_daily_ratio':float(group.observed_daily_ratio.iloc[0]),
                      'gate_q10':cutoff, 'outside_training_min':bool(group.outside_training_min.iloc[0])}
            record.update({key+'_SSE':stats(group,key)['sse_kw2'] for key in MODES})
            rows.append(record)
        daily_out = pd.DataFrame(rows)
        gain = daily_out.hrrr_physics_SSE - daily_out.tail_isotonic_half_SSE
        selected = daily_out['tail']
        info.append({'fold':tag,'nominal_first_issue_utc':str(pd.to_datetime(issue,unit='s',utc=True)),
                     'train_days':int(len(train)),'train_first':train.day.min(),'train_last':train.day.max(),
                     'last_training_end_utc':str(pd.to_datetime(train.end.max(),unit='s',utc=True)),
                     'gate_q10':cutoff, 'validation_days':int(len(valid)), 'validation_days_gated':int(valid['tail'].sum()),
                     'gated_below_train_min':int((valid['tail']&valid.outside_training_min).sum()),
                     'validation_calendar_days':int((pd.Timestamp(stop)-pd.Timestamp(start)).days),
                     'training_ratio_range':[float(train.GEFS_daily_ratio.min()),float(train.GEFS_daily_ratio.max())],
                     'isotonic_x':model.X_thresholds_.tolist(),'isotonic_y':model.y_thresholds_.tolist(),
                     'all':{name:stats(paired,name) for name in MODES},
                     'gated':{name:stats(paired[paired['tail']],name) for name in MODES},
                     'gated_improved_days':int(((gain>0)&selected).sum()),'gated_gain_kw2':float(gain[selected].sum())})
        predictions.append(paired)
        day_scores.append(daily_out)
    return pd.concat(predictions),pd.concat(day_scores),info


def main():
    parser=ArgumentParser(description=__doc__)
    for arg in ('raw','gefs','coast','native-flux','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    a=parser.parse_args()
    quarter, meter_hashes = raw_meter(a.raw)
    frame, source_hashes = published_weather(a.gefs,a.coast,a.native_flux,quarter)
    daily, exclusions = complete_days(frame)
    predictions, scores, folds = replay(frame,daily)
    output = a.output
    output.mkdir(parents=True, exist_ok=True)
    q = predictions['tail']
    daily.to_csv(output/'development_daily_features.csv',index=False)
    predictions.to_csv(output/'development_quarter_forecasts.csv.gz',index=False)
    scores.to_csv(output/'development_daily_scores.csv',index=False)
    total = {which:{name:stats(part,name) for name in MODES}
             for which,part in (('all',predictions),('gated',predictions[q]))}
    receipt = {'meter_sha256':meter_hashes,'data_sha256':source_hashes,
               'code_sha256':{Path(mod.__file__).name:file_hash(Path(mod.__file__)) for mod in (coastal_model,coastal_weather,coastal_flux)},
               'sample_start':START,'sample_end_exclusive':AFTER,'eligible_days':len(daily), 'exclusions':exclusions,
               'weight':WEIGHT,'gate_quantile':TAIL,'minimum_GEFS_energy_coverage':MIN_GEFS_ENERGY_COVERAGE,
               'GEFS_availability':'original receipt at or before 23:45 local issue',
               'HRRR_availability':'same archive policy: cycle plus 4h before issue. Actual release stamps unavailable',
               'mode':'Coastal physics, no incumbent fitted after any validation block, fully causal isotonic on prior observed days',
               'folds':folds,'total':total,
               'quarter_output_sha256':file_hash(output/'development_quarter_forecasts.csv.gz'),
               'day_output_sha256':file_hash(output/'development_daily_scores.csv')}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'folds':[{'name':z['fold'],'train':z['train_days'],'grid':z['gate_q10'],'v':z['validation_days'],
                                  'triggered':z['validation_days_gated'],'gain':z['gated_gain_kw2'],
                                  'improved_days':z['gated_improved_days']} for z in folds], 'total':total},indent=2))


if __name__=='__main__':
    main()
