"""Reporting for per-image GPS distances."""


def gps_summary_fields(report):
    return {
        f"{split}_gps_{measure}_m": report[split][f"location_{metric}_m"]
        for split in ("validation", "test")
        for measure, metric in (("mean", "mean"), ("p50", "median"), ("p90", "p90"))
    }


def format_gps_metrics(metrics, digits=2):
    return (
        f"mean {metrics['location_mean_m']:.{digits}f} m, "
        f"P50 {metrics['location_median_m']:.{digits}f} m, "
        f"P90 {metrics['location_p90_m']:.{digits}f} m"
    )


def format_gps_comparison(row):
    return " | ".join(
        f"{label} GPS mean {row[f'{split}_gps_mean_m']:.2f} m, "
        f"P50 {row[f'{split}_gps_p50_m']:.2f} m, P90 {row[f'{split}_gps_p90_m']:.2f} m"
        for split, label in (("validation", "validation"), ("test", "local test"))
    )
