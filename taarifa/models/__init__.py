from taarifa.models.catboost_pipeline import TrainResult, train_catboost
from taarifa.models.extratrees_pipeline import EtTrainResult, train_extra_trees
from taarifa.models.lgbm_pipeline import LgbmTrainResult, train_lightgbm
from taarifa.models.rf_pipeline import RfTrainResult, train_rf
from taarifa.models.xgb_pipeline import XgbTrainResult, train_xgboost

__all__ = [
    "TrainResult",
    "train_catboost",
    "EtTrainResult",
    "train_extra_trees",
    "LgbmTrainResult",
    "train_lightgbm",
    "NgbTrainResult",
    "train_ngboost",
    "RfTrainResult",
    "train_rf",
    "XgbTrainResult",
    "train_xgboost",
]


def __getattr__(name: str):
    if name in ("NgbTrainResult", "train_ngboost"):
        from taarifa.models import ngboost_pipeline as _ngb

        return getattr(_ngb, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
