"""Bounded AT2 cruise search; every accepted speed must pass the original preflight."""
import math


def speed_range(minimum, maximum):
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in (minimum, maximum)) or not (0 < minimum == maximum <=350 or 20 <= minimum <= maximum <= 350):
        raise ValueError("AT2 painting speed range must be an exact positive cruise up to 350 mm/s or satisfy 20 <= minimum <= maximum <= 350 mm/s")
    return float(minimum), float(maximum)


def search_speed(minimum, maximum, attempt, stop=lambda: None):
    """Try six descending cruise levels, refining the first passing bracket.

    A passing sample is a certificate, not proof other speeds are impossible.
    No interpolation or assumed monotonic feasibility is used for acceptance.
    """
    minimum, maximum = speed_range(minimum, maximum)
    failures = []
    previous = None
    for speed in dict.fromkeys(maximum - (maximum-minimum)*i/5 for i in range(6)):
        stop()
        value, error = attempt(speed)
        if error is None and value is not None:
            best = speed, value
            if previous is not None:
                high = previous
                for _ in range(2):
                    stop()
                    mid = (high + best[0])/2
                    value, error = attempt(mid)
                    if error is None and value is not None:
                        best = mid, value
                    else:
                        high = mid
            return best[0], best[1], failures
        failures.append(f"{speed:.1f} mm/s: {error or 'no certified path'}")
        previous = speed
    return None, None, failures

