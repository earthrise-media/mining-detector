#!/usr/bin/env python3
"""
Lay out the published product trees, with clean names and provenance sidecars.

Two trees, neither ever checked in:

  data/staging_source-coop/   public: patches only
  data/staging_gs/            internal: the above plus cumulatives, dissolves, SAM2

Consumer filenames drop the model version and the isolation parameters --
``Amazon_ACA_48px_v4.10b-..._0.40_2018-01-01_2018-12-31_t0.43_d5_3km_t-iso0.75``
becomes ``amazon_basin_2018_t0.43_t-iso0.75`` -- so each directory gets a
``config.txt`` recording what produced it. That is not redundant with
MANIFEST.yaml: **the data leaves the repo and the manifest does not**, and a
directory copied out of context has to stay identifiable. Two vintage-ambiguity
incidents in one week argued for this; see docs/design/pipeline.md.

Thresholds in names are trimmed of trailing zeros -- ``t0.4``, ``t-iso0.8``, not
``t0.40``/``t-iso0.80`` -- consistently across raw, postprocessed and directory
names.

Copies rather than links: the staged trees are self-contained artifacts to push,
and a hardlink would make editing a staged file silently edit the source.

Idempotent -- a destination of the right size is left alone -- and it verifies
that every expected period is present rather than staging whatever it finds.

Usage:
    python scripts/stage_outputs.py --periods 2018 2019 ... Q226 [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO / "core"))

from periods import Period
from postprocess import PostprocessConfig
from pipeline_config import (ALL_CURRENT_PERIODS, ANDES_TAG, ANDES_THRESHOLD,
                             BASE, COOP, GS, LOOSE, MODEL, RAW_TAG,
                             RAW_THRESHOLD, RECORD, SAM2, SOURCE_COOP,
                             STRINGENT, postprocess_tag)

RAW_THRESHOLD_G = "0.4"          # consumer-facing name, one decimal
LOOSE_TAG = postprocess_tag(*LOOSE)
STRINGENT_TAG = postprocess_tag(*STRINGENT)



#: Periods that appear as *published* cumulative layers. An annual period covered
#: by its own quarters is a witness, not a layer -- 2025 lets 2024 confirm but is
#: not published, since coverage past the last confirmed year arrives quarterly.
#: Mirrors persistence.published_periods; kept as data because staging must not
#: ask for a file the pipeline deliberately does not write.
def published_periods(periods):
    quartered = {Period.parse(t).year for t in periods
                 if not Period.parse(t).is_annual}
    return [t for t in periods
            if not (Period.parse(t).is_annual and Period.parse(t).year in quartered)]


@dataclass
class Product:
    """One directory of the staged output."""
    name: str
    dest: Path                       # relative to each tree it appears in
    trees: Sequence[Path]
    path_for: Callable[[str], Path]            # period tag -> working-tree path
    rename: Callable[[str], str]               # period tag -> destination name
    per_period: bool = True
    sidecar: Optional[str] = None
    #: Restrict to periods that are published as layers.
    published_only: bool = False


def span(tag: str) -> str:
    return Period.parse(tag).date_span


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------

def raw_amazon(tag: str) -> Path:
    return BASE / "raw_detections" / f"Amazon_ACA_{MODEL}_{RAW_TAG}_{span(tag)}.geojson"


def raw_andes(tag: str) -> Path:
    return (BASE / "raw_detections" / "andes_supplemental"
            / f"andes_supplemental_{MODEL}_{ANDES_TAG}_{span(tag)}.geojson")


def postprocessed(tag: str, t_main: float = LOOSE[0], t_iso: float = LOOSE[1]
                  ) -> Path:
    tag_ = postprocess_tag(t_main, t_iso)
    return (BASE / f"postprocessed_{tag_}"
            / f"Amazon_ACA_{MODEL}_{RAW_TAG}_{span(tag)}_{tag_}.geojson")


def postprocessed_strict(tag: str) -> Path:
    return postprocessed(tag, *STRINGENT)


def cumulative(tag: str) -> Path:
    return BASE / "cumulative" / f"Amazon_ACA_{MODEL}_cumulative2018-{tag}.geojson"


def cumulative_dissolved(tag: str) -> Path:
    return (BASE / "cumulative_dissolved"
            / f"Amazon_ACA_{MODEL}_cumulative2018-{tag}-dissolved.geojson")


def dissolved_diff(tag: str) -> Path:
    return (BASE / "cumulative_dissolved" / "diffs"
            / f"Amazon_ACA_{MODEL}_growth_{tag}-dissolved.geojson")


def patch_diff(tag: str) -> Path:
    return (BASE / "cumulative" / "patch_diffs"
            / f"Amazon_ACA_{MODEL}_growth_{tag}.geojson")


PRODUCTS = [
    Product("raw detections (basin)", Path("raw_detections"),
            (SOURCE_COOP, GS), raw_amazon,
            lambda t: f"amazon_basin_{t}_t{RAW_THRESHOLD_G}.geojson",
            sidecar="raw"),
    Product("raw detections (andes)", Path("raw_detections"),
            (SOURCE_COOP, GS), raw_andes,
            lambda t: f"andes_supplemental_{t}_t{ANDES_TAG}.geojson"),
    Product("postprocessed t0.43", Path("postprocessed"),
            (SOURCE_COOP, GS), postprocessed,
            lambda t: f"amazon_basin_{t}_t{LOOSE[0]:g}_t-iso{LOOSE[1]:g}.geojson",
            sidecar="pp043"),
    Product("postprocessed t0.55", Path(f"postprocessed_{STRINGENT_TAG}"),
            (GS,), postprocessed_strict,
            lambda t: f"amazon_basin_{t}_t{STRINGENT[0]:g}_t-iso{STRINGENT[1]:g}.geojson",
            sidecar="pp055"),
    Product("cumulative patches", Path("cumulative"), (GS,), cumulative,
            lambda t: f"amazon_basin_cumulative_2018-{t}.geojson",
            published_only=True),
    Product("patch diffs", Path("cumulative/patch_diffs"), (GS,), patch_diff,
            lambda t: f"amazon_basin_growth_{t}.geojson",
            published_only=True),
    Product("cumulative dissolved", Path("cumulative_dissolved"), (GS,),
            cumulative_dissolved,
            lambda t: f"amazon_basin_cumulative_2018-{t}-dissolved.geojson",
            published_only=True),
    Product("dissolved diffs", Path("cumulative_dissolved/diffs"), (GS,),
            dissolved_diff,
            lambda t: f"amazon_basin_growth_{t}-dissolved.geojson",
            published_only=True),
]

SIDECARS = {
    "raw": ("model = {model}\n"
            "region = Amazon_ACA (six subregions, concatenated and deduplicated)\n"
            "supplemental = andes_supplemental, clipped to its boundary\n"
            "pred_threshold = {raw:g} (basin), {andes:g} (andes supplemental)\n"
            "postprocessing = none\n"
            "coordinate_precision = {precision}\n"),
    "pp043": ("model = {model}\n"
              "source = raw detections at pred_threshold {raw:g}\n"
              "t_main = {loose_main:g}\nt_iso = {loose_iso:g}\nk = {k}\n"
              "isolation_km = {iso}\n"
              "note = the loose per-period set; SAM2 is prompted from this\n"
              "coordinate_precision = {precision}\n"),
    "pp055": ("model = {model}\n"
              "source = raw detections at pred_threshold {raw:g}\n"
              "t_main = {strict_main:g}\nt_iso = {strict_iso:g}\nk = {k}\n"
              "isolation_km = {iso}\n"
              "note = the stringent set; stands in for temporal evidence at the "
              "provisional edge\n"
              "coordinate_precision = {precision}\n"),
}


def write_sidecar(kind: str, directory: Path, dry_run: bool) -> None:
    text = SIDECARS[kind].format(
        model=MODEL, k=PostprocessConfig.k,
        iso=PostprocessConfig.isolation_km,
        precision=PostprocessConfig.coordinate_precision,
        raw=RAW_THRESHOLD, andes=ANDES_THRESHOLD,
        loose_main=LOOSE[0], loose_iso=LOOSE[1],
        strict_main=STRINGENT[0], strict_iso=STRINGENT[1])
    if not dry_run:
        (directory / "config.txt").write_text(text)


def mask_provenance(run_dirs: Sequence[Path]) -> str:
    """Summarise the per-run mask_config.txt files for the folder above them.

    Read rather than declared: the SAM2 checkpoint and weights are resolved at
    run time, so no constant in this repo holds them -- the run's own sidecar is
    the only record. Fields common to every run are reported as such; a field
    that differs is listed per value, so a mixed folder says so instead of
    asserting uniformity.
    """
    seen: dict = {}
    for d in run_dirs:
        cfg = d / "mask_config.txt"
        if not cfg.is_file():
            seen.setdefault("_missing", set()).add(d.name)
            continue
        for line in cfg.read_text().splitlines():
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            key, _, val = line.partition("=")
            val = val.split("#")[0].strip()
            if key.strip().endswith(("checkpoint", "weights")):
                val = Path(val).name          # drop the run machine's paths
            seen.setdefault(key.strip(), set()).add(val)

    n = len(run_dirs)
    out = [f"# Summarised from the mask_config.txt in each of {n} run directories.",
           f"detection_model = {MODEL}",
           "segmentation = fine-tuned SAM2, prompted in the near field of view "
           "around each detection"]
    for key in ("sam2_checkpoint", "finetuned_weights", "sam2_model_cfg",
                "prior_sigma", "smoothing_sigma", "logit_clamp", "logits_stored"):
        vals = seen.get(key)
        if not vals:
            continue
        if len(vals) == 1:
            out.append(f"{key} = {vals.pop()}")
        else:
            out.append(f"{key} = varies across runs; see each mask_config.txt")
            out += [f"    {v}" for v in sorted(vals)]
    if "_missing" in seen:
        out.append(f"# no mask_config.txt in: {', '.join(sorted(seen['_missing']))}")
    return "\n".join(out) + "\n"


def copy(src: Path, dst: Path, dry_run: bool) -> str:
    """Copy unless the destination is the same size and no older.

    Size alone would keep a stale copy: a rebuilt raster can land at the same
    byte count as the one it replaces. The mtime check costs nothing.
    """
    if (dst.exists() and dst.stat().st_size == src.stat().st_size
            and dst.stat().st_mtime >= src.stat().st_mtime):
        return "skip"
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return "copy"


def inbox_model(inbox: Path) -> Optional[str]:
    """The model the pulled bucket was written by, from any product sidecar."""
    for rel in ("raw_detections/config.txt", "postprocessed/config.txt",
                "mining_scar_masks/config.txt"):
        f = inbox / rel
        if not f.is_file():
            continue
        for line in f.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() in ("model", "detection_model"):
                return value.strip()
    return None


#: Each staging tree, the bucket it syncs to, and prefixes that live on the
#: bucket but never in staging. archived/ is the January vintage, kept on Source
#: Cooperative deliberately; publish uses no --delete so it survives.
TREES = {
    "gs": (GS, RECORD, ()),
    "source-coop": (SOURCE_COOP, COOP, ("archived/",)),
}


def _bucket_keys(url: str) -> Set[str]:
    """Relative paths of every object under ``url``."""
    if url.startswith("gs://"):
        cmd = ["gcloud", "storage", "ls", "--recursive", f"{url}/**"]
        prefix = url.rstrip("/") + "/"
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"listing {url} failed:\n{proc.stderr.strip()}")
        return {line[len(prefix):] for line in proc.stdout.splitlines()
                if line.startswith(prefix) and not line.endswith("/")}

    bucket, _, key_prefix = url[len("s3://"):].partition("/")
    cmd = ["aws", "s3", "ls", "--recursive", f"s3://{bucket}/{key_prefix}/"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"listing {url} failed:\n{proc.stderr.strip()}")
    out = set()
    for line in proc.stdout.splitlines():
        parts = line.split(None, 3)          # date, time, size, key
        if len(parts) == 4 and parts[2].isdigit():
            key = parts[3]
            if key.startswith(key_prefix + "/"):
                key = key[len(key_prefix) + 1:]
            if key and not key.endswith("/"):
                out.add(key)
    return out


def verify(which: str) -> int:
    """Check every staged file reached the bucket.

    A sync exiting 0 is not evidence: gsutil cp -I has reported success having
    copied 2 of 15,752 objects here, and aws s3 sync has dropped 2 of 48. Compare
    by name, so the answer says which file rather than how many.

    Only one direction is an error. Objects on the bucket that staging does not
    have are expected -- publish uses no --delete, so a superseded layer lingers
    until removed by hand.
    """
    tree, url, bucket_only = TREES[which]
    if not tree.is_dir():
        raise SystemExit(f"no staging tree at {tree}")
    local = {str(f.relative_to(tree)) for f in tree.rglob("*") if f.is_file()}
    remote = _bucket_keys(url)

    # An empty listing is a listing problem, not a transfer problem. Reported as
    # "everything is missing" it reads as a catastrophic sync and invites a 19 GB
    # re-upload to fix what is usually a URL or a credential.
    if local and not remote:
        raise SystemExit(
            f"{url} listed no objects at all, while {tree.name} holds "
            f"{len(local):,} files.\n"
            f"  That is a listing failure rather than a failed sync -- check the "
            f"URL and that the\n"
            f"  credentials can read it. Do not re-run the sync on this.")

    missing = sorted(local - remote)
    surplus = remote - local
    excluded = {k for k in surplus
                if any(k.startswith(pre) for pre in bucket_only)}
    extra = sorted(surplus - excluded)

    print(f"  {tree.name} vs {url}")
    note = ""
    if excluded:
        where = (f"the folder {bucket_only[0]}" if len(bucket_only) == 1
                 else f"the folders {', '.join(bucket_only)}")
        note = f"  ({where} retains {len(excluded):,} older files)"
    print(f"    {len(local):,} staged, {len(remote):,} on the bucket{note}")
    if not missing:
        print(f"    all staged files present")
    else:
        print(f"    {len(missing)} staged file(s) MISSING from the bucket:")
        for k in missing[:10]:
            print(f"      {k}")
        if len(missing) > 10:
            print(f"      ... and {len(missing) - 10} more")
        print(f"    re-run the sync; this is what a silent drop looks like")
    if extra:
        print(f"    {len(extra)} on the bucket and not in staging, left alone:")
        for k in extra[:5]:
            print(f"      {k}")
        if len(extra) > 5:
            print(f"      ... and {len(extra) - 5} more")
    return len(missing)


def restore(inbox: Path, periods: Sequence[str], dry_run: bool,
            force: bool = False) -> int:
    """Copy consumer-named files out of a pulled inbox into working-tree names.

    The inverse of ``stage()``, walking the same ``PRODUCTS`` table, so the two
    directions cannot disagree about which published name belongs to which
    working file. Only the record tree is restored; it holds everything the
    public subset does, and more.

    A file already present locally is kept unless ``force``: it is usually one a
    run in progress has recomputed. Comparison is by size, since the inbox carries
    download mtimes.

    Returns the number of periods the record holds in some products and not
    others.
    """
    placed = present = 0
    absent: Dict[str, List[str]] = {}    # period tag -> products lacking it
    expected: Dict[str, int] = {}        # period tag -> products that should have it
    differs: List[str] = []
    seen: Set[Path] = set()

    def place(src: Path, dst: Path, tag: Optional[str] = None) -> None:
        nonlocal placed, present
        seen.add(src)
        if tag:
            expected[tag] = expected.get(tag, 0) + 1
        if not src.is_file():
            if tag:
                absent.setdefault(tag, []).append(src.parent.name)
            return
        if dst.exists():
            if dst.stat().st_size == src.stat().st_size:
                present += 1
                return
            if not force:
                differs.append(dst.name)
                return
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        placed += 1

    # Published names carry no model version, so only the sidecar can catch one
    # vintage being restored into another's folder.
    found = inbox_model(inbox)
    if found and found != MODEL:
        raise SystemExit(
            f"the fetched bucket was written by {found!r}, but this tree is "
            f"configured for {MODEL!r}.\n"
            f"  Published paths carry no model version, so nothing downstream "
            f"would notice the mix.\n"
            f"  Either point MODEL in core/pipeline_config.py at {found!r}, or "
            f"pull from the bucket holding {MODEL!r} -- MANIFEST.yaml records "
            f"which bucket that is.")
    if not found:
        print("  ! no config.txt sidecar in the inbox; cannot confirm the model "
              "vintage matches")

    print(f"restoring from {inbox}"
          + ("  (dry run)" if dry_run else "")
          + ("  (force: local files will be overwritten)" if force else ""))

    def line(label: str, before: Tuple[int, int, int]) -> None:
        d = (placed - before[0], present - before[1], len(differs) - before[2])
        print(f"  {label:<28} {d[0]:>3} restored {d[1]:>3} present"
              + (f"  {d[2]} DIFFER, kept local" if d[2] else ""))

    for product in PRODUCTS:
        if GS not in product.trees:
            continue
        before = (placed, present, len(differs))
        wanted = published_periods(periods) if product.published_only else periods
        for tag in wanted:
            place(inbox / product.dest / product.rename(tag),
                  product.path_for(tag), tag)
        line(product.name, before)

    before = (placed, present, len(differs))
    for dst, name, trees in singleton_items():
        if GS in trees:
            place(inbox / name, dst)
    line("top-level layers", before)

    # mining_scar_masks/ arrives by its own verbatim sync.
    strays = sorted(f for f in inbox.rglob("*")
                    if f.is_file() and f not in seen
                    and "mining_scar_masks" not in f.parts
                    and f.name not in ("README.md", "config.txt")
                    and not f.name.endswith(".aux.xml"))

    by_date = lambda t: Period.parse(t).sort_key
    carried = sorted((t for t in periods
                      if len(absent.get(t, [])) < expected.get(t, 0)), key=by_date)
    partial = sorted((t for t, miss in absent.items()
                      if 0 < len(miss) < expected.get(t, 0)), key=by_date)

    untouched = sorted((t for t in periods
                        if len(absent.get(t, [])) == expected.get(t, 0)
                        and any(pr.path_for(t).is_file() for pr in PRODUCTS
                                if GS in pr.trees)), key=by_date)

    print(f"\n  {placed} restored, {present} already present, "
          f"{len(differs)} differing")
    if carried:
        print(f"  the record covers {len(carried)} periods, "
              f"{carried[0]} to {carried[-1]}")
    if untouched:
        print(f"  on disk but not on the record, left untouched: "
              f"{', '.join(untouched)}")
    if partial:
        for t in partial:
            print(f"  INCOMPLETE on the record: {t} missing from "
                  f"{len(absent[t])} of {expected[t]} products "
                  f"({', '.join(absent[t])})")
        print("  the whole-history stages would recompute from less than they "
              "should; fix the bucket before running them")
    if differs:
        print(f"  local copy kept, differs from the record: {differs[:4]}"
              f"{' ...' if len(differs) > 4 else ''}")
        print("  re-run with --force to take the record's version instead")
    if strays:
        print(f"  {len(strays)} inbox file(s) no product claims, "
              f"e.g. {[x.name for x in strays[:3]]}")
    return len(partial)


def expected_relpaths(periods: Sequence[str]) -> dict:
    """Per tree, the set of relative paths stage() is responsible for.

    Derived from the same PRODUCTS/singleton definitions stage() walks, so the
    two cannot drift. ``mining_scar_masks/`` is returned as a prefix rather than
    enumerated: it holds ~257,000 tile files, and listing them to compare would
    cost more than it tells us.

    The point is to catch what should *not* be there. Anything dropped into a
    staging tree gets published -- a quarto preview left README.html and twelve
    bootstrap assets under README_files/ in the public tree, which the next sync
    would have shipped to consumers alongside the data.
    """
    trees: dict = {GS: set(), SOURCE_COOP: set()}
    prefixes: dict = {GS: {"mining_scar_masks/"}, SOURCE_COOP: set()}

    for product in PRODUCTS:
        wanted = published_periods(periods) if product.published_only else periods
        for tree in product.trees:
            for tag in wanted:
                if product.path_for(tag).is_file():
                    trees[tree].add(str(product.dest / product.rename(tag)))
            if product.sidecar:
                trees[tree].add(str(product.dest / "config.txt"))

    for src, name, tgt in singleton_items():
        if not src.is_file():
            continue                 # stage() reports the missing source itself
        for tree in tgt:
            trees[tree].add(name)
            if src.suffix == ".tif":
                trees[tree].add(name + ".aux.xml")

    for _tpl, dest, _label in READMES:
        trees[dest].add("README.md")
    trees[GS].add("mining_scar_masks/config.txt")
    return {"files": trees, "prefixes": prefixes}


def check_trees(periods: Sequence[str]) -> dict:
    """Compare each staging tree against what stage() is responsible for.

    Both directions matter and they fail differently. Extra files get published
    -- that is the quarto case. Missing files mean an incomplete product goes out
    under a complete-looking name, which is worse, because nothing downstream
    would flag it.
    """
    spec = expected_relpaths(periods)
    out = {}
    for tree, allowed in spec["files"].items():
        if not tree.is_dir():
            continue
        prefixes = spec["prefixes"][tree]
        found = {str(f.relative_to(tree)) for f in tree.rglob("*") if f.is_file()}
        stray = sorted(f for f in found - allowed
                       if not any(f.startswith(pre) for pre in prefixes))
        missing = sorted(allowed - found)
        if stray or missing:
            out[tree] = {"stray": stray, "missing": missing}
    return out


def stage(periods: Sequence[str], dry_run: bool) -> int:
    missing_total = 0
    for product in PRODUCTS:
        for tree in product.trees:
            out = tree / product.dest
            if not dry_run:
                out.mkdir(parents=True, exist_ok=True)
            copied = skipped = 0
            missing: List[str] = []
            wanted = published_periods(periods) if product.published_only else periods
            for tag in wanted:
                src = product.path_for(tag)
                if not src.is_file():
                    missing.append(tag)
                    continue
                action = copy(src, out / product.rename(tag), dry_run)
                copied += action == "copy"
                skipped += action == "skip"
            if product.sidecar:
                write_sidecar(product.sidecar, out, dry_run)
            missing_total += len(missing)
            label = f"{product.name} -> {tree.name}/{product.dest}"
            print(f"  {label:<62} {copied:>3} copied {skipped:>3} present"
                  + (f"   MISSING {missing}" if missing else ""))
    return missing_total


# Each tree gets its own README: the public mirror carries a subset of the
# products and a different audience, so one shared file would have to hedge on
# every path. Same token set, so the substitution below is unchanged.
READMES = (
    (REPO / "scripts/templates/amw_published_README.md", GS, "staging_gs"),
    (REPO / "scripts/templates/source_coop_README.md", SOURCE_COOP,
     "staging_source-coop"),
)


def render_readme(periods: Sequence[str], dry_run: bool,
                  today: Optional[str] = None) -> int:
    """Render every bucket README into its tree."""
    return sum(_render_one(tpl, dest, label, periods, dry_run, today)
               for tpl, dest, label in READMES)


def _render_one(template: Path, dest: Path, label: str,
                periods: Sequence[str], dry_run: bool,
                today: Optional[str] = None) -> int:
    """Render one bucket README into its tree.

    Only the date and the coverage line change per period, so the prose lives in
    a version-controlled template and the pipeline fills those in -- a README
    edited by hand goes stale the first refresh nobody remembers to update it.

    Substitution is a plain replace rather than str.format: the template is
    markdown full of braces-adjacent syntax, and format() would be one stray
    brace away from failing.
    """
    if not template.is_file():
        print(f"  README: template missing at {template}")
        return 1

    years = sorted(t for t in periods if Period.parse(t).is_annual)
    quarters = sorted((t for t in periods if not Period.parse(t).is_annual),
                      key=lambda t: Period.parse(t).sort_key)
    if today is None:
        from datetime import date
        today = date.today().strftime("%-d %B %Y")

    text = template.read_text()
    # drop the template's own editing note; it is not for consumers
    text = "\n".join(l for l in text.splitlines()
                      if not l.startswith(("<!--", "     Edit this template")))
    for token, value in (("${updated}", today), ("${model}", MODEL),
                         ("${years}", f"{years[0]}\u2013{years[-1]}" if years else "none"),
                         ("${quarters}", f"{quarters[0]}\u2013{quarters[-1]}"
                          if quarters else "none")):
        text = text.replace(token, value)
    if "${" in text:
        leftover = [l for l in text.splitlines() if "${" in l]
        print(f"  README {label}: unsubstituted token(s): {leftover}")
        return 1

    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "README.md").write_text(text.lstrip("\n") + "\n")
    print(f"  README -> {label}/README.md  ({today}, {len(years)} years, "
          f"{len(quarters)} quarters)")
    return 0


def run_dirs(tag: str) -> List[Path]:
    """SAM2 run directories for one period.

    An annual period is segmented twice, basin and andes supplemental; a quarter
    once, from patch_diffs. sam2_mask.py names each directory after the detections
    file that prompted it, so the names follow from the period.
    """
    period = Period.parse(tag)
    if period.is_annual:
        span = period.date_span
        return [SAM2 / f"Amazon_ACA_{MODEL}_{RAW_TAG}_{span}_{LOOSE_TAG}",
                SAM2 / f"andes_supplemental_{MODEL}_{ANDES_TAG}_{span}"]
    return [SAM2 / f"Amazon_ACA_{MODEL}_growth_{tag}"]


def stage_mask_dirs(periods: Sequence[str], dry_run: bool) -> int:
    """Copy the SAM2 run directories, under the published name.

    Destination is ``mining_scar_masks/``, not ``sam2/`` -- consumers get the
    product name, and it matches the prefix prior vintages already used. Run
    directory names keep their long form: they identify which detection set
    prompted the segmentation, which is the one thing a mask tile cannot
    otherwise tell you.
    """
    dest_root = GS / "mining_scar_masks"
    if not dry_run:
        dest_root.mkdir(parents=True, exist_ok=True)
    runs = [d for tag in periods for d in run_dirs(tag) if d.is_dir()]
    absent = [d.name for tag in periods for d in run_dirs(tag) if not d.is_dir()]
    if absent:
        print(f"  mask dirs: no run directory for {len(absent)} period(s): "
              f"{', '.join(absent[:3])}{' ...' if len(absent) > 3 else ''}")
    if not dry_run:
        (dest_root / "config.txt").write_text(mask_provenance(runs))

    # A run directory is published whole: every tile it holds is an output. The
    # onset rasters are not -- persistence_masks/ is also where the basin product
    # is assembled and where mask review writes, so it is named file by file. A
    # directory that both receives derived work and is copied wholesale publishes
    # whatever lands in it.
    files = [f for d in sorted(runs) for f in sorted(d.rglob("*")) if f.is_file()]
    onsets = sorted((SAM2 / "persistence_masks")
                    .glob("mask_onset_*_bounded_growth.tif*"))
    if not onsets:
        print("  mask dirs: no onset rasters in persistence_masks/; "
              "run persist-masks first")
    files += onsets

    copied = skipped = 0
    for f in files:
        action = copy(f, dest_root / f.relative_to(SAM2), dry_run)
        copied += action == "copy"
        skipped += action == "skip"
    total_gb = sum(f.stat().st_size for f in files) / 1e9
    print(f"  mask dirs -> staging_gs/mining_scar_masks/  {len(runs)} runs "
          f"+ {len(onsets)} onset rasters, "
          f"{total_gb:.1f} GB: {copied} copied, {skipped} present")
    return 0


def ensure_statistics(raster: Path, dry_run: bool) -> bool:
    """Make sure ``raster`` has a current .aux.xml of full statistics.

    Computed once on the source and copied to each tree rather than scanned per
    tree: it is a full pass over 118 Gpx and takes minutes. Full, not
    ``-approx_stats`` -- onset pixels are 0.0985% of the raster, so approximate
    sampling finds none of them, reports STATISTICS_VALID_PERCENT=0, and GIS
    software then draws an empty layer. That is the failure this sidecar exists
    to prevent, so the cheap option is the wrong one.

    Skipped when the sidecar is already newer than the raster.
    """
    aux = raster.with_suffix(raster.suffix + ".aux.xml")
    if aux.is_file() and aux.stat().st_mtime >= raster.stat().st_mtime:
        return False
    if dry_run:
        print(f"  statistics: would compute for {raster.name}")
        return False
    aux.unlink(missing_ok=True)          # stale stats would otherwise be reused
    subprocess.run(["gdalinfo", "-stats", str(raster)],
                   check=True, capture_output=True, text=True)
    return True


def singleton_items():
    """(source, published name, trees) for the layers promoted to each tree top.

    A function rather than an inline list so expected_relpaths() and
    stage_singletons() cannot disagree about what belongs at the top of a tree.
    """
    return [
        (BASE / "cumulative" / f"Amazon_ACA_{MODEL}_detections.geojson",
         "amazon_basin_detections.geojson", (SOURCE_COOP, GS)),
        (SAM2 / "persistence_masks" / "amazon_basin_mining_scar_masks.tif",
         "amazon_basin_mining_scar_masks.tif", (SOURCE_COOP, GS)),
    ]


def stage_singletons(dry_run: bool) -> int:
    """The two first-year layers, promoted to the top of each tree."""
    missing = 0
    items = singleton_items()
    for src, name, trees in items:
        for tree in trees:
            if not src.is_file():
                print(f"  {name:<62} MISSING source {src}")
                missing += 1
                continue
            if not dry_run:
                tree.mkdir(parents=True, exist_ok=True)
            action = copy(src, tree / name, dry_run)
            print(f"  {name:<62} {action} -> {tree.name}/")

    # Statistics sidecars, after the rasters are in place. Documented as part of
    # the product, so the pipeline produces them rather than leaving them to hand,
    # where they go stale the first time a raster is rebuilt.
    for src, name, trees in items:
        if src.suffix != ".tif" or not src.is_file():
            continue
        fresh = ensure_statistics(src, dry_run)
        aux = src.with_suffix(src.suffix + ".aux.xml")
        if not aux.is_file():
            continue
        for tree in trees:
            act = copy(aux, tree / (name + ".aux.xml"), dry_run)
            print(f"  {name + '.aux.xml':<62} {act} -> {tree.name}/"
                  + ("   (recomputed)" if fresh else ""))
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--periods", nargs="+", default=ALL_CURRENT_PERIODS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", type=Path, metavar="INBOX",
                    help=("Restore working-tree files from a fetched copy of the "
                          "record bucket, reversing the publish rename. Reports "
                          "what the bucket was missing. See "
                          "`pipeline.py restore-data-tree`."))
    ap.add_argument("--verify", choices=sorted(TREES),
                    help="Check every file in a staging tree reached its bucket. "
                         "Lists the bucket, so it needs credentials.")
    ap.add_argument("--force", action="store_true",
                    help="With --restore, overwrite local files that differ from "
                         "the bucket. Off by default: a differing local file is "
                         "usually one this run recomputed.")
    args = ap.parse_args()

    if args.verify:
        raise SystemExit(1 if verify(args.verify) else 0)

    if args.restore:
        if not args.restore.is_dir():
            raise SystemExit(f"no such inbox: {args.restore}")
        raise SystemExit(1 if restore(args.restore, args.periods,
                                      args.dry_run, args.force) else 0)

    print(f"staging {len(args.periods)} periods"
          f"{'  (dry run)' if args.dry_run else ''}\n")
    missing = stage(args.periods, args.dry_run)
    print()
    missing += stage_singletons(args.dry_run)
    print()
    missing += stage_mask_dirs(args.periods, args.dry_run)
    print()
    missing += render_readme(args.periods, args.dry_run)
    print(f"\n{'DRY RUN, nothing written' if args.dry_run else 'staged'}"
          f"  —  {missing} missing input(s)")
    if missing:
        print("Missing inputs are not fatal here, but a published tree should "
              "have none: check before publishing.")


if __name__ == "__main__":
    main()
