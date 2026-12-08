"""Matched supplementary estimands. This module has no data-access entry point."""

import numpy as np

from .final_confirmation import primary_result
from .final_fit import coverage_interval
from .independent_workflow import CONTROLS, case, squared_by_issue


def supported_blocks(supported, lead):
    """Count fixed, complete blocks on the scheduled time axis with observed support."""
    length = max(3, lead // 5)
    full_size = (len(supported) // length) * length
    return int(supported[:full_size].reshape(-1, length).any(axis=1).sum())


def evaluate_case(truth, contributors, maps, primary, selected, dates, lead, domain):
    if len(dates) != 96 or any((right - left).total_seconds() != 5 * 86400
                               for left, right in zip(dates, dates[1:])):
        raise ValueError("The original 96 consecutive scheduled issue slots are required")
    pred, lower, upper, _, controls = maps
    mask = np.isfinite(truth) & domain
    scorable = mask.any(axis=(1, 2))
    blocks = supported_blocks(scorable, lead)
    reporting = dict(scheduled_issues=len(dates), scorable_issues=int(scorable.sum()),
                     empty_issues=int((~scorable).sum()), observed_cells=int(mask.sum()),
                     empty_issue_dates=[d.isoformat() for d, present in zip(dates, scorable, strict=True) if not present],
                     supported_temporal_blocks=blocks)
    if not scorable.any():
        return dict(metrics={}, primary=dict(status="INCONCLUSIVE", reason="No observed target support"),
                    band=dict(status="INCONCLUSIVE", coverage=None, available_cells=0),
                    strata=[], controls={}, support=reporting)
    detail = case(truth[scorable], contributors[scorable], (*[a[scorable] for a in maps[:4]], controls[:, scorable]),
                  primary, selected, [d for d, observed in zip(dates, scorable, strict=True) if observed], lead, domain)
    # The frozen case function above supplies metrics on observed cells. All inference below
    # uses the full chronology so empty slots stay in paired draws and block positions.
    calendar = np.arange(len(dates))
    if blocks < 4:
        detail["primary"] = dict(status="INCONCLUSIVE", reason="Fewer than four supported temporal blocks")
    elif not scorable.all():
        reference = controls[CONTROLS.index(primary)]
        detail["primary"] = primary_result(squared_by_issue(truth, pred, mask),
                                           squared_by_issue(truth, reference, mask), calendar, lead,
                                           identical_predictions=np.array_equal(pred[mask], reference[mask]))
    if detail["primary"]["status"] == "EQUALITY" and primary != selected:
        detail["primary"].update(status="INCONCLUSIVE", reason="Distinct methods are identical on observed support")
    available = mask & np.isfinite(lower) & np.isfinite(upper)
    n_band = available.sum(axis=(1, 2))
    band = detail["band"]
    band_blocks = supported_blocks(n_band > 0, lead)
    band["supported_temporal_blocks"] = band_blocks
    if band_blocks < 4:
        band.update(status="INCONCLUSIVE", coverage_lo=None, coverage_hi=None)
    else:
        n_covered = (available & (truth >= lower) & (truth <= upper)).sum(axis=(1, 2))
        if not scorable.all():
            band["coverage_lo"], band["coverage_hi"] = coverage_interval(n_covered, n_band, calendar, lead,
                {"bootstrap_minimum_nominal_blocks":4, "bootstrap_seed":2023, "bootstrap_draws":9999})
        if band["coverage_lo"] is None or band["coverage_hi"] is None:
            band["status"] = "INCONCLUSIVE"
    detail["support"] = reporting
    return detail
