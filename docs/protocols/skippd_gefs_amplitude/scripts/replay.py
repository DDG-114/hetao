"""Reconstruct first-day frozen forecast and input timestamps for observational diagnostics."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from open_solar import day_analogue as day, front_risk, ndfd_model
from open_solar.gefs_revision import RevisionWeather
from open_solar.goes_day_model import CloudArchive
from open_solar.run import file_hash

parser = front_risk.parser(__doc__)
for name in ('prior-gefs', 'prior-source', 'frozen-model'):
    parser.add_argument('--' + name, type=Path, required=True)
a = front_risk.arguments(parser)
with threadpool_limits(limits=3):
    cfg = ndfd_model.saved(a.frozen_model)
    expected = {'satellite_file': a.satellites, 'gefs_weather': a.gefs,
                'gefs_source': a.gefs_source, 'gefs_prior_cycle': a.prior_gefs,
                'gefs_prior_source': a.prior_source}
    for key, path in expected.items():
        if file_hash(path) != cfg['inputs'][key]:
            raise ValueError(f'Frozen source hash changed: {key}')
    up = ndfd_model.Upstream(a)
    meter = day.library_meter(a.data)
    sat = CloudArchive(a.satellites)
    ensemble = RevisionWeather(a.gefs, a.prior_gefs)
    models = joblib.load(a.frozen_model / 'risk.joblib')
    a.output.mkdir(exist_ok=True, parents=True)
    names = ('roof_vicinity', 'west_offshore', 'north_bay', 'north_coast', 'far_northwest', 'south_inland')
    for tag in ('pretest', 'test'):
        print('building', tag, flush=True)
        meta, first, valid, issues, ref, x, cycles, receipts, base = front_risk.first_day_state(
            up, sat, meter, None, ensemble, tag == 'pretest', 4)
        if cfg['training_last_interval_end_utc'] > issues.min():
            raise ValueError('Risk model trained after earliest replay issue')
        candidates, p50, p72 = front_risk.candidates(models, x, ref, base[first].reshape(-1,96))
        forecast = sum(weight * candidates[key].to_numpy() for key, weight in cfg['weights'].items())
        issue_repeated = np.repeat(issues, 96)
        sat_input, sat_stamp, sat_earlier = sat.features(issues, 45)
        mid = ref['start'].ravel() + 450
        weather, verified_weather_time = ensemble.lookup(issue_repeated, mid, 0)
        assert np.array_equal(receipts.ravel(), verified_weather_time)
        out = valid.reset_index(drop=True).copy()
        out['prediction_kw'] = 30 * forecast
        out['coastal_kw'] = 30 * base[first]
        out['amp_kw'] = 30 * ref['amplitude'].ravel()
        out['p50'] = p50.ravel()
        out['p72'] = p72.ravel()
        out['roof_shortwave_ratio'] = ref['ensemble_shortwave'][0].ravel()
        out['roof_shortwave_ratio_spread'] = ref['ensemble_shortwave'][1].ravel()
        out['gefs_uploaded'] = verified_weather_time
        out['sat_created'] = np.repeat(sat_stamp, 96)
        out['sat_earlier_created'] = np.repeat(sat_earlier, 96)
        for j, name in enumerate(names):
            out['cloud_' + name] = np.repeat(sat_input[:,j],96)
            out['cloud_earlier_' + name] = np.repeat(sat_input[:,j+6],96)
        for j, name in enumerate(('roof', 'west_offshore', 'northwest')):
            start = 6 * j
            for k, val in enumerate(('precip','cloud','shortwave')):
                out[f'gefs_{name}_{val}'] = weather[:, start+k]
        assert not np.any((out.gefs_uploaded >= 0) & (out.gefs_uploaded > out.issue_utc))
        assert not np.any((out.sat_created >= 0) & (out.sat_created + 2700 > out.issue_utc))
        assert not np.any((out.sat_earlier_created >= 0) & (out.sat_earlier_created + 9900 > out.issue_utc))
        out.to_csv(a.output / (tag + '.csv.gz'), index=False)
        print(tag, len(out), out.issue_utc.min(), out.issue_utc.max(), flush=True)
