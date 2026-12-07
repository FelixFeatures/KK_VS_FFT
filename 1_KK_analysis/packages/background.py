"""background.py -- dedicated Marana background (dark) runs: which one belongs to a run.

A dark run is a run with the fast shutter closed (run table column Fast_Shutter == 'Closed'): camera offset + readout
noise, no FEL light. Many runs the logbook calls 'background' were taken with the shutter OPEN (FEL on, e.g. empty
cell); they are not darks. The background frame itself is `marana.mean_frame(dark)`.

    import background, marana, runtable
    rt = runtable.load()
    dark = background.dark_for(58039, rt)                    # from the run table -> 58038
    dark = background.dark_for(58039, rt, source='logbook')  # dark named in the logbook (bg_runs_logbook)
    bg = marana.mean_frame(dark)                             # background frame (marana_dim_1, marana_dim_2)
"""
import re
import warnings


def dark_runs(rt):
    """Run numbers with the fast shutter closed."""
    return [int(r) for r in rt.index[rt['Fast_Shutter'].eq('Closed')]]


def _runs_in(text):
    return [int(x) for x in re.findall(r'\b5\d{4}\b', str(text))] if isinstance(text, str) else []


def _nearest(run, pool):
    # closest run number; on a tie the earlier run
    return min(pool, key=lambda r: (abs(r - run), r))


def dark_for(run, rt, source='auto'):
    """The dark run to subtract from ``run``.

    source='auto':    the nearer of the runs in ``dark_runs_auto`` (closed-shutter runs of the same logbook day);
                      if the column is empty (e.g. Wednesday 13.05, no dark taken), the nearest closed-shutter run of
                      any day, with a warning.
    source='logbook': the closed-shutter run named in ``bg_runs_logbook`` (the logbook text also names 0 mbar
                      references, these are skipped); error if the logbook names none.
    """
    run = int(run)
    darks = dark_runs(rt)
    if run in darks:
        warnings.warn(f'run {run} is itself a dark run')
    if source == 'auto':
        listed = _runs_in(rt.loc[run, 'dark_runs_auto'])
        if listed:
            return _nearest(run, listed)
        d = _nearest(run, [r for r in darks if r != run])
        warnings.warn(f'run {run}: no dark run on the same day (dark_runs_auto empty), using nearest dark {d} '
                      f'({rt.loc[d, "logbook_day"]})')
        return d
    if source == 'logbook':
        named = _runs_in(rt.loc[run, 'bg_runs_logbook'])
        found = [r for r in named if r in darks]
        if not found:
            raise ValueError(f'run {run}: logbook names no dark run (bg_runs_logbook: '
                             f'{rt.loc[run, "bg_runs_logbook"]!r}); use source="auto" or give the run number')
        return _nearest(run, found)
    raise ValueError(f"source must be 'auto' or 'logbook', not {source!r}")

