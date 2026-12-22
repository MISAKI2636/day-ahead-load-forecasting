"""Small temporal-integrity check, without the UCI data."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from load_forecasting.config import load_config
from load_forecasting.features.build_features import build_direct_model_dataset
from load_forecasting.uncertainty.conformal_calibration import rolling_conformal_calibration

cfg = load_config()
hours = pd.date_range("2012-01-01", periods=24*24, freq="h")
frame = pd.DataFrame({"timestamp":hours, "load":100+np.cos(np.arange(len(hours))*np.pi/12)})
d1 = build_direct_model_dataset(frame, cfg)
origin = d1.forecast_origin.min()
frame.loc[frame.timestamp >= origin,"load"] += 1000
d2 = build_direct_model_dataset(frame,cfg)
x, y = (df[df.forecast_origin==origin].reset_index(drop=True) for df in (d1,d2))
assert len(x) == 24
assert np.allclose(y.y-x.y, 1000)
pd.testing.assert_frame_equal(x.drop(columns="y"), y.drop(columns="y"))
samples = pd.DataFrame(dict(horizon=[1,1],forecast_origin=["2014-07-01","2014-07-02"],
    target_timestamp=["2014-07-01","2014-07-02"],lower=[90,90],upper=[110,110],
    y=[114,100],split=["test","test"],method=["demo","demo"]))
result = rolling_conformal_calibration(samples)
assert result.calibration_adjustment.tolist() == [0,4]
print("PASS | 24 horizons | future perturbation unchanged features | calibration 0 -> 4")
