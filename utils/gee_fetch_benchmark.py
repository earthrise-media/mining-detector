"""Measure what `DataConfig.native_scale_fetch` costs and what it changes.

The coarse Sentinel-2 bands can be fetched on their own grid instead of being
rendered onto the tile's 10 m grid, where they cost the same per output pixel
as a 10 m band while carrying 1/4 (20 m) or 1/36 (60 m) of the information.
That saves real compute, but it is not free: Earth Engine evaluates the whole
chain in the projection it is asked for, so a 60 m request also evaluates
Cloud Score+ at 60 m, and the set of scenes entering the median can differ
from the set at the co-located 10 m pixels.

So the flag defaults to "off", and this script is how you decide whether to
turn it on: it fetches the same tiles under each mode and reports both sides
of the trade -- wall clock and output pixels against per-band pixel
differences.

    python gee_fetch_benchmark.py --start_date 2025-01-01 --end_date 2025-04-01 \
        --lat -6.12 --lon -57.33 --lat -4.41 --lon -55.98

Wall clock is a proxy, not a bill. It moves with queueing and with what the
Earth Engine cache already holds, so run it more than once before trusting a
number, and read the output-pixel column as the part that is deterministic.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

import numpy as np

import gee
import tile_utils

MODES = ["off", "60m", "all"]


def valid_date(s: str) -> str:
    import re
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    raise argparse.ArgumentTypeError(f"Not a valid date: '{s}'.")


def fetch_all(tiles, start_date, end_date, base_kwargs, mode):
    """Fetch every tile under one mode. Returns (stack, seconds)."""
    config = gee.DataConfig(native_scale_fetch=mode, **base_kwargs)
    extractor = gee.GEE_Data_Extractor(start_date, end_date, config)

    t0 = time.perf_counter()
    arrays = [extractor.get_tile_data(tile) for tile in tiles]
    elapsed = time.perf_counter() - t0

    return arrays, elapsed, config


def output_pixels(config, out_size):
    """Output pixels one tile costs under this config, summed over bands."""
    scales = config.band_scales()
    total = 0.0
    for band in config.bands:
        factor = max(1, round(scales[band] / 10)) if scales[band] else 1
        total += (out_size / factor) ** 2
    return total


def compare(reference, candidate, bands, label):
    """Print per-band differences between two lists of tile arrays."""
    print(f"\n  {label} vs off")
    print(f"    {'band':<5} {'changed px':>11} {'mean |d|':>10} "
          f"{'max |d|':>10} {'mean |d| / mean':>16}")

    for j, band in enumerate(bands):
        ref = np.concatenate([a[:, :, j].ravel() for a in reference])
        cand = np.concatenate([a[:, :, j].ravel() for a in candidate])

        finite = np.isfinite(ref) & np.isfinite(cand)
        ref, cand = ref[finite], cand[finite]
        if ref.size == 0:
            print(f"    {band:<5} {'no finite pixels':>11}")
            continue

        diff = np.abs(cand - ref)
        changed = float(np.mean(diff > 0))
        denom = float(np.mean(np.abs(ref))) or float("nan")
        print(f"    {band:<5} {changed:>10.1%} {diff.mean():>10.3f} "
              f"{diff.max():>10.3f} {diff.mean() / denom:>15.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark native-scale band fetching against the 10 m grid.")
    parser.add_argument("--start_date", type=valid_date, required=True)
    parser.add_argument("--end_date", type=valid_date, required=True)
    parser.add_argument("--lat", type=float, action="append", required=True,
                        help="Tile centre latitude; repeat with --lon per tile")
    parser.add_argument("--lon", type=float, action="append", required=True)

    defaults = gee.DataConfig()
    parser.add_argument("--tilesize", type=int, default=defaults.tilesize)
    parser.add_argument("--pad", type=int, default=defaults.pad)
    parser.add_argument("--collection", type=str, default=defaults.collection,
                        choices=gee.DataConfig.available_collections())
    parser.add_argument("--clear_threshold", type=float,
                        default=defaults.clear_threshold)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)

    args = parser.parse_args()
    if len(args.lat) != len(args.lon):
        parser.error("--lat and --lon must be given the same number of times")

    tiles = [
        tile_utils.CenteredTile(lat, lon, tilesize=args.tilesize + 2 * args.pad)
        for lat, lon in zip(args.lat, args.lon)
    ]
    out_size = tiles[0].tilesize

    # No image_cache_dir: a cached tile would be read from disk and time
    # nothing.
    base_kwargs = dict(
        tilesize=args.tilesize,
        pad=args.pad,
        collection=args.collection,
        clear_threshold=args.clear_threshold,
        image_cache_dir=None,
    )

    print(f"{len(tiles)} tile(s) of {out_size}px, {args.collection}, "
          f"{args.start_date}..{args.end_date}")

    results = {}
    for mode in args.modes:
        arrays, elapsed, config = fetch_all(
            tiles, args.start_date, args.end_date, base_kwargs, mode)
        results[mode] = (arrays, config)
        px = output_pixels(config, out_size)
        print(f"\n{mode:>4}: {elapsed:6.1f} s total, "
              f"{elapsed / len(tiles):5.1f} s/tile, "
              f"{px / 1e6:6.2f} M output px/tile")

    if "off" in results:
        ref_arrays, ref_config = results["off"]
        ref_px = output_pixels(ref_config, out_size)
        for mode in args.modes:
            if mode == "off":
                continue
            arrays, config = results[mode]
            saved = 1 - output_pixels(config, out_size) / ref_px
            print(f"\n{mode}: {saved:.1%} fewer output pixels than off")
            compare(ref_arrays, arrays, ref_config.bands, mode)
    else:
        print("\n(no 'off' run: nothing to compare against)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
