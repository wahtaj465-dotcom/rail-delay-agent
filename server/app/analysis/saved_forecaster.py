from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.analysis.predict import FEATURES

logger = logging.getLogger(__name__)

SERVER_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_DIR = (
    SERVER_ROOT
    / "datasets"
    / "models"
    / "real_pilot_v1"
)


class ModelArtifactError(RuntimeError):
    """Missing, incompatible or corrupted model artifact."""


class FeatureValidationError(ValueError):
    """Invalid features supplied to the inference engine."""


def checksum(path: Path) -> str:
    sha = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            sha.update(block)

    return sha.hexdigest()


class SavedQuantileForecaster:
    """
    Load and serve previously trained quantile models.

    This class performs inference only.
    It does not train or modify model artifacts.
    """

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
    ) -> None:

        self.model_dir = Path(model_dir)

        self.metadata_path = (
            self.model_dir / "model_metadata.json"
        )

        self.p50_path = (
            self.model_dir / "quantile_p50.joblib"
        )

        self.p90_path = (
            self.model_dir / "quantile_p90.joblib"
        )

        self.metadata: dict = {}
        self.models: dict = {}

        self._loaded = False

    @property
    def ready(self) -> bool:
        return self._loaded

    @property
    def model_version(self) -> str:

        return str(
            self.metadata.get(
                "model_version",
                "unknown",
            )
        )

    def load(self) -> None:
        """Validate and load trusted local model artifacts."""

        if self._loaded:
            return

        for path in [
            self.metadata_path,
            self.p50_path,
            self.p90_path,
        ]:

            if not path.is_file():

                raise ModelArtifactError(
                    f"Missing model artifact: {path}"
                )

        try:

            metadata = json.loads(
                self.metadata_path.read_text(
                    encoding="utf-8"
                )
            )

            if metadata["features"] != list(FEATURES):

                raise ModelArtifactError(
                    "Model feature names or order mismatch"
                )

            if metadata["sklearn_version"] != sklearn.__version__:

                raise ModelArtifactError(
                    "Scikit-learn version mismatch: "
                    f"trained={metadata['sklearn_version']}, "
                    f"runtime={sklearn.__version__}"
                )

            if metadata["quantiles"] != [0.50, 0.90]:

                raise ModelArtifactError(
                    "Incorrect model quantiles"
                )

            for path in [
                self.p50_path,
                self.p90_path,
            ]:

                expected = metadata[
                    "artifact_checksums"
                ][path.name]

                if checksum(path) != expected:

                    raise ModelArtifactError(
                        f"Checksum mismatch: {path.name}"
                    )

            # Only load trusted, locally generated artifacts.
            p50 = joblib.load(self.p50_path)
            p90 = joblib.load(self.p90_path)

            models = {
                0.50: p50,
                0.90: p90,
            }

            for q, model in models.items():

                if not callable(
                    getattr(model, "predict", None)
                ):

                    raise ModelArtifactError(
                        f"P{int(q * 100)} has no predict method"
                    )

                if model.n_features_in_ != len(FEATURES):

                    raise ModelArtifactError(
                        "Incorrect model feature count"
                    )

                if list(model.feature_names_in_) != list(FEATURES):

                    raise ModelArtifactError(
                        "Incorrect model feature order"
                    )

                if model.quantile != q:

                    raise ModelArtifactError(
                        f"Incorrect quantile: {q}"
                    )

                if model.loss != "quantile":

                    raise ModelArtifactError(
                        "Incorrect model loss function"
                    )

            self.metadata = metadata
            self.models = models
            self._loaded = True

            logger.info(
                "Loaded saved railway forecasting models: %s",
                self.model_version,
            )

        except ModelArtifactError:
            raise

        except Exception as exc:

            raise ModelArtifactError(
                f"Unable to load saved models: {exc}"
            ) from exc

    def validate_features(
        self,
        features: pd.DataFrame,
    ) -> pd.DataFrame:

        if not isinstance(features, pd.DataFrame):

            raise FeatureValidationError(
                "Features must be a pandas DataFrame"
            )

        if features.columns.duplicated().any():

            raise FeatureValidationError(
                "Duplicate feature columns"
            )

        missing = [
            feature
            for feature in FEATURES
            if feature not in features.columns
        ]

        if missing:

            raise FeatureValidationError(
                f"Missing model features: {missing}"
            )

        try:

            # Enforce the original training feature order.
            frame = features[list(FEATURES)].astype(float)

        except (TypeError, ValueError) as exc:

            raise FeatureValidationError(
                "Model features must be numeric"
            ) from exc

        if not np.isfinite(
            frame.to_numpy(dtype=float)
        ).all():

            raise FeatureValidationError(
                "Features contain missing or infinite values"
            )

        return frame

    def predict_raw(
        self,
        features: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:

        if not self.ready:

            raise ModelArtifactError(
                "Models are not loaded. Call load() first."
            )

        frame = self.validate_features(features)

        if frame.empty:

            return (
                np.array([], dtype=float),
                np.array([], dtype=float),
            )

        p50 = self.models[0.50].predict(frame)
        p90 = self.models[0.90].predict(frame)

        p50 = np.asarray(p50, dtype=float)
        p90 = np.asarray(p90, dtype=float)
        if p50.shape != (len(frame),) or p90.shape != (len(frame),):
            raise ModelArtifactError("Unexpected model prediction shape")

        if not (
            np.isfinite(p50).all()
            and np.isfinite(p90).all()
        ):

            raise ModelArtifactError(
                "Model generated non-finite predictions"
            )

        return p50, p90

    def predict(
        self,
        features: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:

        p50, p90_raw = self.predict_raw(features)

        # Same quantile ordering policy as offline evaluation.
        p90 = np.maximum(p90_raw, p50)

        return p50, p90

    def predict_frame(
        self,
        features: pd.DataFrame,
    ) -> pd.DataFrame:

        p50, p90_raw = self.predict_raw(features)

        p90 = np.maximum(p90_raw, p50)

        return pd.DataFrame(
            {
                "pred_p50": p50,
                "pred_p90_raw": p90_raw,
                "pred_p90": p90,
                "quantile_crossing": p90_raw < p50,
                "p50_p90_width": p90 - p50,
            },
            index=features.index,
        )

    def info(self) -> dict:

        return {
            "ready": self.ready,
            "model_version": self.model_version,
            "model_directory": str(self.model_dir),
            "algorithm": self.metadata.get("algorithm"),
            "features": list(FEATURES),
            "quantiles": [0.50, 0.90],
            "training_rows": self.metadata.get(
                "training_rows"
            ),
            "training_label_cutoff": self.metadata.get(
                "training_label_cutoff"
            ),
            "runtime_sklearn_version": sklearn.__version__,
            "inference_only": True,
            "production_deployed": False,
        }
