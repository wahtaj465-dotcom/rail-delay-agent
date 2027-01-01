
"""Request schemas for the historical forecasting API."""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class HistoricalForecastRequest(BaseModel):
    """Caller-supplied departure observation for forecasting.

    The observation is not treated as verified live railway data.
    Station sequence numbers are zero-based.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    train_no: Annotated[
        str,
        Field(
            strict=True,
            pattern=r"^[0-9]{5}$",
            description="Supported five-digit railway train number.",
            examples=["12635", "03407"],
        ),
    ]

    run_date: Annotated[
        date,
        Field(
            description="Journey origin date in YYYY-MM-DD format.",
            examples=["2026-12-31"],
        ),
    ]

    from_seq: Annotated[
        int,
        Field(
            strict=True,
            ge=0,
            description="Zero-based departure station sequence.",
            examples=[2],
        ),
    ]

    current_delay: Annotated[
        float,
        Field(
            strict=True,
            allow_inf_nan=False,
            description=(
                "Caller-supplied departure delay in minutes. "
                "Negative values represent early departure."
            ),
            examples=[25.0],
        ),
    ]

    @field_validator("run_date", mode="before")
    @classmethod
    def validate_run_date(cls, value: object) -> date:
        """Accept only a valid calendar date or ISO date string."""

        if type(value) is date:
            return value

        if not isinstance(value, str):
            raise ValueError(
                "run_date must use YYYY-MM-DD format."
            )

        if re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
            value,
        ) is None:
            raise ValueError(
                "run_date must use YYYY-MM-DD format."
            )

        try:
            return date.fromisoformat(value)

        except ValueError as exc:
            raise ValueError(
                "run_date must be a valid calendar date."
            ) from exc

    @field_validator("current_delay", mode="before")
    @classmethod
    def validate_current_delay(
        cls,
        value: object,
    ) -> float:
        """Reject booleans, numeric strings and nonnumeric values."""

        if type(value) not in (int, float):
            raise ValueError(
                "current_delay must be a JSON number."
            )

        try:
            return float(value)

        except (OverflowError, ValueError) as exc:
            raise ValueError(
                "current_delay must be a finite number."
            ) from exc
