ROMS simulations now refuse requested run durations that are not an integral number of effective time steps (within 0.5 microseconds), instead of silently shortening the run.
- Forge validates effective time steps at blueprint generation and rejects ``run_time_overrides.time_stepping.ntimes``, which is not propagated as an override to the emitted ROMS blueprint. Set compatible dates and ``dt`` instead.
- ``spinup_ramp`` validates each generated segment unless ``ntimes`` is explicitly present in the step's overrides; it cannot inspect overrides in an external blueprint file.
