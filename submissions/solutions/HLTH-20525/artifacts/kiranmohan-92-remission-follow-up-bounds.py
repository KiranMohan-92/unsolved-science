"""HLTH-20525. Run with Python 3. No downloads or patient-level inputs.

In each pair, the first arm is silastic-ring bypass and the second is sleeve.
Pullman et al. (doi:10.1007/s11695-023-06635-x), Results and Table 2,
report the seven-year flow and counts without diabetes medication.
Murphy et al. (doi:10.2337/dc21-2498), Table 2, report five-year counts.
Use the available cases (53, 55) at year five, excluding imputed counts.

The target here is the raw difference among survivors. Deaths are separate.
No adjustment for sampling error, selection or confounding is implied.
"""

from fractions import Fraction


def rate_bounds(positive, assessed, survivors):
    if not 0 <= positive <= assessed <= survivors or not survivors:
        raise ValueError("inconsistent survivor counts")
    missing = survivors - assessed
    return Fraction(positive, survivors), Fraction(positive + missing, survivors)


def overlap(first, second, population):
    """Bounds on participants documented at both visits from counts alone."""
    if not 0 <= min(first, second) <= max(first, second) <= population:
        raise ValueError("inconsistent visit counts")
    # Maximal separation and nesting of the two sets attain the two endpoints.
    return max(0, first + second - population), min(first, second)


def points(value):
    return f"{100 * float(value):+.1f}"


def main():
    randomized = (56, 58)
    deaths = (2, 4)
    survivors = tuple(n - d for n, d in zip(randomized, deaths))
    assessed = (50, 39)
    # Strictly below the indicated HbA1c threshold, off glucose-lowering drugs.
    for cutoff, year5, year7 in [
        ("6.0%", (25, 18), (23, 12)),
        ("6.5%", (33, 28), (31, 14)),
    ]:
        left, right = [
            rate_bounds(y, a, n) for y, a, n in zip(year7, assessed, survivors)
        ]
        # Minimize the first rate and maximize the second, then reverse.
        low, high = left[0] - right[1], left[1] - right[0]
        observed = Fraction(year7[0], assessed[0]) - Fraction(year7[1], assessed[1])
        print(f"Below {cutoff}, percentage points, bypass minus sleeve")
        print(f"  Assessed only {points(observed)}")
        print(f"  All survivors {points(low)} to {points(high)}")
        print(f"  Includes zero {low <= 0 <= high}")
        for arm, a, b, n in zip(("Bypass", "Sleeve"), year5, year7, randomized):
            small, large = overlap(a, b, n)
            print(f"  {arm} documented at both visits {small} to {large}")
    # Separate visits leave the intervening course unknown even for linked cases.


if __name__ == "__main__":
    main()
