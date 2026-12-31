from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from app.analysis.predict import (
    FEATURES,
    Profiles,
    build_pairs,
    scheduled_times,
    timetable_frame,
)
from app.analysis.saved_forecaster import (
    DEFAULT_MODEL_DIR,
    FeatureValidationError,
    ModelArtifactError,
    SavedQuantileForecaster,
    checksum,
)
from app.core.catalog import Network

SERVER_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_NETWORK = (
    SERVER_ROOT
    / "app"
    / "config"
    / "network_real.json"
)

FROZEN_PROFILE_SHA256 = (
    "06a879432a543dbb55c2a0737f52a209f72"
    "a4a729cd116129f9c6ae6fbcad2ed"
)


REAL_NETWORK_SHA256 = (
    "f6394bbee979f407b278b972507b702aec"
    "57efe66615ecdeb6be5bdfd70bfe85"
)


class RuntimeFeatureBuilder:
    """
    Generate inference features from railway timetables
    and observed departure delays.

    Uses frozen historical profiles from real_pilot_v1.
    Does not train models or access future observations.
    """

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        network_path: Path | str = DEFAULT_NETWORK,
    ):

        self.model_dir = Path(model_dir)
        self.network_path = Path(network_path)

        self.profile_path = (
            self.model_dir / "frozen_profiles.json"
        )

        self.forecaster = SavedQuantileForecaster(
            self.model_dir
        )

        self.network = None
        self.profiles = None
        self.profile_cutoff = None
        self.profile_metadata = {}
        self._loaded = False
        self._network_sha256 = None

    @property
    def ready(self):

        return self._loaded

    def load(self):

        if self.ready:
            return

        self.forecaster.load()

        for path in [
            self.network_path,
            self.profile_path,
        ]:

            if not path.is_file():

                raise ModelArtifactError(
                    f"Missing runtime artifact: {path}"
                )

        try:

            network_bytes = self.network_path.read_bytes()
            network_hash = hashlib.sha256(network_bytes).hexdigest()

            if network_hash != REAL_NETWORK_SHA256:
                raise ModelArtifactError("Railway network checksum mismatch")

            if checksum(self.profile_path) != FROZEN_PROFILE_SHA256:

                raise ModelArtifactError(
                    "Frozen profile checksum mismatch"
                )

            data = json.loads(
                self.profile_path.read_text(
                    encoding="utf-8"
                )
            )

            if data["schema_version"] != 1:

                raise ModelArtifactError(
                    "Unsupported profile schema"
                )

            if data["model_version"] != self.forecaster.model_version:

                raise ModelArtifactError(
                    "Model and profile version mismatch"
                )

            if data["features"] != list(FEATURES):

                raise ModelArtifactError(
                    "Profile feature schema mismatch"
                )

            if data["timezone"] != "Asia/Kolkata":

                raise ModelArtifactError(
                    "Unexpected profile timezone"
                )

            if data["model_metadata_sha256"] != checksum(
                self.forecaster.metadata_path
            ):

                raise ModelArtifactError(
                    "Profiles belong to different model metadata"
                )

            cutoff = pd.Timestamp(
                data["profile_cutoff"]
            )

            model_cutoff = pd.Timestamp(
                self.forecaster.metadata[
                    "training_label_cutoff"
                ]
            )

            if cutoff != model_cutoff:

                raise ModelArtifactError(
                    "Model and profile cutoff mismatch"
                )

            raw = data["profiles"]

            profiles = Profiles(

                station_month={
                    (
                        row["station"],
                        int(row["month"]),
                    ): float(row["value"])
                    for row in raw["station_month"]
                },

                station_hour={
                    (
                        row["station"],
                        int(row["hour"]),
                    ): float(row["value"])
                    for row in raw["station_hour"]
                },

                station={
                    str(key): float(value)
                    for key, value
                    in raw["station"].items()
                },

                train={
                    str(key): float(value)
                    for key, value
                    in raw["train"].items()
                },
            )

            for name in [
                "station_month",
                "station_hour",
                "station",
                "train",
            ]:

                values = getattr(profiles, name)

                if len(values) != data["profile_counts"][name]:

                    raise ModelArtifactError(
                        f"Profile count mismatch: {name}"
                    )

                if not all(
                    math.isfinite(v)
                    for v in values.values()
                ):

                    raise ModelArtifactError(
                        f"Invalid profile values: {name}"
                    )

            network = Network.model_validate_json(network_bytes)

            if set(network.by_number) != set(profiles.train):

                raise ModelArtifactError(
                    "Network train coverage mismatch"
                )

            if not set(profiles.station).issubset(
                network.by_code
            ):

                raise ModelArtifactError(
                    "Unknown station in frozen profiles"
                )

            self.network = network
            self.profiles = profiles
            self.profile_cutoff = cutoff
            self.profile_metadata = data
            self._network_sha256 = network_hash
            self._loaded = True

        except ModelArtifactError:
            raise

        except Exception as exc:

            raise ModelArtifactError(
                f"Runtime initialization failed: {exc}"
            ) from exc

    def validate_observation(
        self,
        train_no,
        run_date,
        from_seq,
        current_delay,
    ):

        if not self.ready:

            raise ModelArtifactError(
                "Runtime builder is not loaded"
            )

        if not isinstance(train_no, str):

            raise FeatureValidationError(
                "Train number must be a string"
            )

        train_no = train_no.strip()

        if train_no not in self.network.by_number:

            raise FeatureValidationError(
                f"Unknown pilot train: {train_no}"
            )

        train = self.network.by_number[train_no]

        try:

            if isinstance(run_date, str):

                journey_date = date.fromisoformat(
                    run_date
                )

            elif type(run_date) is date:

                journey_date = run_date

            else:

                raise ValueError(
                    "Expected a date or ISO date string"
                )

        except (ValueError, TypeError) as exc:

            raise FeatureValidationError(
                "Invalid journey date; use YYYY-MM-DD"
            ) from exc

        if pd.Timestamp(journey_date) < self.profile_cutoff:

            raise FeatureValidationError(
                "Journey predates frozen profile cutoff"
            )

        if (
            isinstance(from_seq, bool)
            or not isinstance(from_seq, Integral)
        ):

            raise FeatureValidationError(
                "Stop sequence must be an integer"
            )

        from_seq = int(from_seq)

        if not 0 <= from_seq < len(train.stops):

            raise FeatureValidationError(
                "Stop sequence outside train route"
            )

        if isinstance(current_delay, bool):

            raise FeatureValidationError(
                "Departure delay must be numeric"
            )

        try:

            delay = float(current_delay)

        except (ValueError, TypeError) as exc:

            raise FeatureValidationError(
                "Departure delay must be numeric"
            ) from exc

        if not math.isfinite(delay):

            raise FeatureValidationError(
                "Departure delay must be finite"
            )

        return (
            train,
            journey_date,
            from_seq,
            delay,
        )

    def build_features(
        self,
        train_no: str,
        run_date: date | str,
        from_seq: int,
        current_delay: float,
    ) -> pd.DataFrame:

        train, journey_date, from_seq, delay = (
            self.validate_observation(
                train_no,
                run_date,
                from_seq,
                current_delay,
            )
        )

        columns = [
            "train_no",
            "run_date",
            "seq_k",
            "seq_j",
            "origin_station",
            "target_station",
            "prediction_time",
            "target_scheduled_arrival",
            "profile_cutoff",
            *FEATURES,
        ]

        if from_seq == len(train.stops) - 1:

            return pd.DataFrame(
                columns=columns
            )

        # Reuse the original timetable implementation.
        frame = timetable_frame(
            train,
            journey_date,
            self.network,
        )

        frame = frame.sort_values(
            "seq"
        ).reset_index(drop=True)

        # Only the current departure observation is known.
        frame["arr_delay"] = np.nan
        frame["dep_delay"] = np.nan

        frame.loc[
            frame["seq"] == from_seq,
            "dep_delay",
        ] = delay

        times = scheduled_times(
            train,
            journey_date,
        )

        scheduled_departure = times[from_seq][1]

        if scheduled_departure is None:

            raise FeatureValidationError(
                "Current stop has no scheduled departure"
            )

        prediction_time = (
            pd.Timestamp(scheduled_departure)
            + pd.Timedelta(minutes=delay)
        )

        if prediction_time < self.profile_cutoff:

            raise FeatureValidationError(
                "Observation predates profile cutoff"
            )

        # Reuse the original ML feature implementation.
        pairs = build_pairs(
            frame,
            self.profiles,
        )

        pairs = pairs[
            pairs["seq_k"] == from_seq
        ].copy()

        pairs = pairs.rename(
            columns={"station": "target_station"}
        )

        pairs["origin_station"] = (
            train.stops[from_seq].station
        )

        pairs["prediction_time"] = prediction_time

        pairs["profile_cutoff"] = self.profile_cutoff

        arrival_lookup = frame.set_index(
            "seq"
        )["sched_arr"]

        pairs["target_scheduled_arrival"] = (
            pairs["seq_j"].map(arrival_lookup)
        )

        expected_rows = (
            len(train.stops) - from_seq - 1
        )

        if len(pairs) != expected_rows:

            raise FeatureValidationError(
                "Unexpected downstream forecast count"
            )

        if pairs["target_scheduled_arrival"].isna().any():

            raise FeatureValidationError(
                "Missing downstream arrival schedule"
            )

        if not (
            pairs["seq_j"] > from_seq
        ).all():

            raise FeatureValidationError(
                "Invalid downstream station sequence"
            )

        if not np.isfinite(
            pairs[FEATURES].to_numpy(dtype=float)
        ).all():

            raise FeatureValidationError(
                "Non-finite runtime features"
            )

        if (pairs["km_ahead"] < -1e-9).any():

            raise FeatureValidationError(
                "Negative remaining distance"
            )

        return (
            pairs[columns]
            .sort_values("seq_j")
            .reset_index(drop=True)
        )

    def forecast(
        self,
        train_no: str,
        run_date: date | str,
        from_seq: int,
        current_delay: float,
    ) -> pd.DataFrame:

        features = self.build_features(
            train_no,
            run_date,
            from_seq,
            current_delay,
        )

        predictions = self.forecaster.predict_frame(
            features
        )

        if not predictions.index.equals(features.index):
            raise RuntimeError("Prediction index does not match features")

        result = pd.concat(
            [features, predictions],
            axis=1,
        )

        result["eta_p50"] = (
            pd.to_datetime(
                result["target_scheduled_arrival"]
            )
            + pd.to_timedelta(
                result["pred_p50"],
                unit="min",
            )
        )

        result["eta_p90"] = (
            pd.to_datetime(
                result["target_scheduled_arrival"]
            )
            + pd.to_timedelta(
                result["pred_p90"],
                unit="min",
            )
        )

        result["model_version"] = (
            self.forecaster.model_version
        )

        result["schedule_source"] = (
            "historical_network_snapshot"
        )

        result["profile_strategy"] = (
            "frozen_completed_journeys"
        )

        result["is_live_verified"] = False

        result["eta_before_observation"] = (
            result["eta_p50"]
            < result["prediction_time"]
        )

        return result

    def info(self):

        return {
            "ready": self.ready,
            "model_version": (
                self.forecaster.model_version
            ),
            "profile_cutoff": str(
                self.profile_cutoff
            ),
            "network_trains": (
                len(self.network.by_number)
                if self.network is not None
                else 0
            ),
            "network_stations": (
                len(self.network.by_code)
                if self.network is not None
                else 0
            ),
            "profile_counts": (
                self.profile_metadata.get(
                    "profile_counts", {}
                )
            ),
            "network_sha256": (
                self._network_sha256
                if self.ready
                else None
            ),
            "expected_network_sha256": REAL_NETWORK_SHA256,
            "features": list(FEATURES),
            "schedule_source": (
                "historical_network_snapshot"
            ),
            "timezone": "Asia/Kolkata",
            "inference_only": True,
            "live_verified": False,
            "production_deployed": False,
        }
