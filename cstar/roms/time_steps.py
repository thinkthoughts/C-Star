"""Exact time-step divisibility for ROMS runtime and blueprint generators."""

from datetime import timedelta
from decimal import Decimal


def _whole_steps_for_duration(duration: timedelta, dt: float) -> int:
    """Derive an integral step count without shortening the requested run.

    Datetime durations have microsecond resolution. Interpret the decimal
    spelling of the effective namelist dt as the step length and accept at
    most half a microsecond of mismatch. Integer rational arithmetic avoids
    float division and lost subsecond time.
    """
    step = Decimal(str(dt))
    if not step.is_finite() or step <= 0:
        raise ValueError(f"time_stepping.dt must be finite and positive, got {dt}")

    duration_us = (
        duration.days * 86400 + duration.seconds
    ) * 1_000_000 + duration.microseconds
    if duration_us <= 0:
        raise ValueError("Simulation end_date must be after start_date")

    numerator, denominator = step.as_integer_ratio()
    step_us_numerator = numerator * 1_000_000
    run_us_numerator = duration_us * denominator
    quotient, remainder = divmod(run_us_numerator, step_us_numerator)
    ntimes = quotient + (2 * remainder >= step_us_numerator)

    # All quantities above are exact integers. Half a microsecond is the
    # tightest meaningful tolerance for a datetime-defined run duration.
    mismatch_twice_us = 2 * abs(run_us_numerator - ntimes * step_us_numerator)
    if ntimes == 0 or mismatch_twice_us > denominator:
        raise ValueError(
            "Simulation time range must be divisible by the effective "
            f"time_stepping.dt={dt} within 0.5 microseconds; "
            f"duration={duration.total_seconds()} seconds"
        )
    return ntimes

