"""Conservative, loss-aware sizing from equal-rate telemetry summaries."""

import numpy as np

from check_losses import (BUDGET_FRACTIONS, CHARGE_FRACTIONS, DISCHARGE_FRACTION,
                          DT, EFFICIENCY, energy, lowest_cap)


def deficit(power, cap, charge):
    excess = power - cap
    return (np.maximum(excess, 0) / EFFICIENCY - EFFICIENCY * np.minimum(np.maximum(-excess, 0), charge)) * DT


def block_summary(power, samples, measured_minimum):
    blocks = power.reshape(-1, samples)
    low = blocks.min(axis=1) if measured_minimum else np.zeros(len(blocks))
    high = blocks.max(axis=1)
    return moment_inputs(low, high, blocks.sum(axis=1), samples)


def moment_inputs(low, high, totals, samples):
    span = high - low
    # All n loads lie between l and h. Express the total above l in units of (h-l).
    fill = np.divide(totals - samples * low, span, out=np.zeros(len(low)), where=span > 0)
    lengths = np.arange(1, samples+1)
    in_window = np.clip(np.minimum(fill[:, None], lengths), 0, lengths)
    n_top = np.floor(in_window)
    remaining = in_window - n_top
    fractional = low[:, None] + remaining * span[:, None]
    return low, high, fractional, n_top, lengths


def moment_statistics(summary, cap, charge):
    low, high, fractional, n_top, lengths = summary
    minimum = deficit(low, cap, charge)[:, None]
    maximum = deficit(high, cap, charge)[:, None]
    # An increasing convex deficit is maximized by allocating the available mass to endpoints.
    upper = (n_top * maximum + (lengths - n_top) * minimum
             + deficit(fractional, cap, charge) - minimum)
    edge = np.maximum(0, upper.max(axis=1))
    return np.column_stack((upper[:, -1], edge, edge, edge))


def sequence_statistics(power_blocks, cap, charge):
    prefix = np.column_stack((np.zeros(len(power_blocks)), deficit(power_blocks, cap, charge).cumsum(axis=1)))
    total = prefix[:, -1]
    return np.column_stack((total, prefix.max(axis=1), total - prefix.min(axis=1),
                            (prefix - np.minimum.accumulate(prefix, axis=1)).max(axis=1)))


def combine_statistics(statistics):
    suffix = 0.0
    best = 0.0
    for total, first, last, inside in statistics:
        best = max(best, inside, suffix + first)
        suffix = max(last, suffix + total)
    return best


def pack_hybrid(power, origin, peak, span):
    raw = power.reshape(-1, 30)
    peak_values = raw.reshape(-1, 3, 10).max(axis=2)
    peak_blocks = peak_values.repeat(10, axis=1)
    low, high, mean = raw.min(axis=1), raw.max(axis=1), raw.mean(axis=1)
    moments = moment_inputs(low, high, mean * 30, 30)
    error = np.zeros((len(raw), 2))
    for cap in np.linspace(origin, peak, 7):
        for fraction in CHARGE_FRACTIONS:
            charge = fraction * span
            reference = sequence_statistics(raw, cap, charge)
            error[:, 0] += (sequence_statistics(peak_blocks, cap, charge) - reference).sum(axis=1)
            error[:, 1] += (moment_statistics(moments, cap, charge) - reference).sum(axis=1)
    use_moments = error[:, 1] < error[:, 0]
    return np.where(use_moments[:, None], np.column_stack((-low, high, mean)), peak_values)


def hybrid_estimator(packed):
    use_moments = np.signbit(packed[:, 0])
    range_rows = packed[use_moments]
    peak_blocks = packed[~use_moments].repeat(10, axis=1)
    moments = moment_inputs(-range_rows[:, 0], range_rows[:, 1], range_rows[:, 2] * 30, 30)

    def estimate(cap, charge):
        stats = np.empty((len(packed), 4))
        stats[use_moments] = moment_statistics(moments, cap, charge)
        stats[~use_moments] = sequence_statistics(peak_blocks, cap, charge)
        return combine_statistics(stats)

    return estimate, int(use_moments.sum())


def compare(power):
    power = power[:len(power) // 60 * 60]
    mean = float(power.mean())
    peak = float(power.max())
    span = peak - mean
    floor = peak - DISCHARGE_FRACTION * span
    reference = energy(power, mean, np.inf, 1, 1)[0]
    # The original internal method labels describe 100 ms data. The actual
    # blocks always use 10, 20 or 30 samples at each trace's own sampling rate.
    peak_on_second = power.reshape(-1, 10).max(axis=1).repeat(10)
    mean_on_second = power.reshape(-1, 10).mean(axis=1).repeat(10)
    two_seconds = block_summary(power, 20, False)
    three_seconds = block_summary(power, 30, True)
    hybrid, range_blocks = hybrid_estimator(pack_hybrid(power, floor, peak, span))
    results = []
    for rate in CHARGE_FRACTIONS:
        charge = rate * span

        def oracle(cap):
            return energy(power, cap, charge, EFFICIENCY, EFFICIENCY)[0]

        estimators = {"actual_100ms": oracle,
                      "mean_1s": lambda c: energy(mean_on_second, c, charge, EFFICIENCY, EFFICIENCY)[0],
                      "peak_1s_upper": lambda c: energy(peak_on_second, c, charge, EFFICIENCY, EFFICIENCY)[0],
                      "peak_mean_2s_upper": lambda c: combine_statistics(moment_statistics(two_seconds, c, charge)),
                      "min_peak_mean_3s_upper": lambda c: combine_statistics(moment_statistics(three_seconds, c, charge)),
                      "hybrid_3s_upper": lambda c: hybrid(c, charge)}
        for cap in np.linspace(floor, peak, 101):
            exact = oracle(cap)
            for name, estimate in estimators.items():
                if name.endswith("_upper") and estimate(cap) + 1e-8 < exact:
                    raise ValueError(f"Undercoverage for {name} at {cap}")
        for fraction in BUDGET_FRACTIONS:
            allowance = fraction * reference
            caps = {name: lowest_cap(estimator, allowance, floor, peak)
                    for name, estimator in estimators.items()}
            violations = {name: oracle(cap) > allowance + 1e-6 for name, cap in caps.items()}
            results.append({"charge_fraction": rate, "budget_fraction": fraction, "budget_wh": allowance,
                            "caps_w": caps, "insufficient": violations})
    return {"cases": results, "blocks_using_range": range_blocks, "blocks_total": len(power) // 30}
