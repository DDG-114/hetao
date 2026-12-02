"""Compare continuous daylight transmission with the frozen Stanford risk correction."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import day_analogue as day
from . import front_risk
from .gefs_revision import RevisionWeather
from .goes_day_model import design as weather_design
from .run import file_hash


def fit_continuous(augmented, old):
    truth = old["labels"][:, :, 0]
    measured = np.isfinite(truth)
    comparable = weather_design(old["weather"], old["day"])
    # Penalize the middle of the daylight window more because the same
    # transmission error there contributes more squared power error.
    daylight_weight = np.maximum(.15, np.cos((day.CENTERS - 13.) * np.pi / 14.) ** 2)
    sample_weight = np.broadcast_to(daylight_weight, truth.shape)[measured]
    fitted = {}
    for tag, features in (("mean_comparable", comparable), ("mean_complete", augmented)):
        estimator = HistGradientBoostingRegressor(max_iter=140, learning_rate=.045, max_leaf_nodes=7,
                                                  min_samples_leaf=70, l2_regularization=16,
                                                  early_stopping=False, random_state=114)
        estimator.fit(features[measured], truth[measured], sample_weight=sample_weight)
        fitted[tag] = estimator
    return fitted


def continuous_candidates(models, features, ref, baseline, incumbent_candidate):
    predecessor, p50, p72 = front_risk.candidates(models, features, ref, baseline)
    incumbent = predecessor[incumbent_candidate].to_numpy().reshape(baseline.shape)
    normal = weather_design(ref["weather"], ref["day"])
    fitted = [models[key].predict(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])
              for key, x in (("mean_comparable", normal), ("mean_complete", features))]
    correction = np.clip(fitted[1] - fitted[0], -.25, .25)
    shifts = np.stack([np.interp(clock, day.CENTERS, change) for clock, change in zip(ref["hour"], correction)])
    amplitude = ref["amplitude"]
    corrected = incumbent + np.where(amplitude > .065, amplitude * shifts, 0.)
    scores = pd.DataFrame({"coastal_baseline": incumbent.ravel(),
                           "conditional_transmission": np.clip(corrected.ravel(), -.02, 1.1)})
    return scores, p50, p72


if __name__ == "__main__":
    parser = front_risk.parser(__doc__)
    parser.add_argument("--prior-gefs", required=True, type=Path)
    parser.add_argument("--prior-source", required=True, type=Path)
    parser.add_argument("--incumbent-risk-fit", required=True, type=Path)
    args = front_risk.arguments(parser)
    previous = json.loads((args.incumbent_risk_fit / "frozen.json").read_text())
    expected = {"risk_change_full": 1.0}
    if args.frontal or not args.gefs or not args.calibrate_risk_effect or previous["weights"] != expected:
        parser.error("Use the four-member west-coast revision baseline")
    if json.loads(args.prior_source.read_text())["sha256"] != file_hash(args.prior_gefs):
        parser.error("The prior GEFS archive does not match its source receipt")
    with threadpool_limits(limits=args.threads):
        front_risk.run(
            args,
            ensemble_loader=partial(RevisionWeather, previous=args.prior_gefs),
            extra_signatures={
                "gefs_prior_cycle": file_hash(args.prior_gefs),
                "gefs_prior_source": file_hash(args.prior_source),
                "incumbent_risk_selection": file_hash(args.incumbent_risk_fit / "frozen.json"),
                "continuous_calibration_code": file_hash(Path(__file__)),
            },
            extend_training=fit_continuous,
            forecasts=partial(continuous_candidates, incumbent_candidate="risk_change_full"),
        )
