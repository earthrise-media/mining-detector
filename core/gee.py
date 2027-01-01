from dataclasses import dataclass
import logging
import os
import threading
from pathlib import Path
from typing import List, Literal, Optional, Tuple, Union, ClassVar, Dict, Any

import ee
from google.api_core import retry
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from concurrent.futures import ThreadPoolExecutor, as_completed

from descarteslabs.geo import DLTile
from tile_utils import CenteredTile, ensure_tile_shape

TileType = Union[DLTile, CenteredTile]

EE_PROJECT = os.environ.get("EE_PROJECT", "earthindex")
_ee_initialized = False
_EE_INIT_LOCK = threading.Lock()


def _ensure_earth_engine_initialized() -> None:
    """Lazily initialize the Earth Engine client (first GEE_Data_Extractor use).

    Thread-safe singleton: ``ee.Initialize`` runs at most once per process, even
    under concurrent first-time calls. This matters because ``ee.Initialize``
    internally fetches ``/algorithms`` and racing duplicate inits contribute to
    429 rate-limit responses.

    If ``GOOGLE_APPLICATION_CREDENTIALS`` is set to a path of a service account JSON
    file, uses :class:`google.oauth2.service_account.Credentials` with the Earth Engine
    scope. Otherwise uses the default client (e.g. user ``earthengine authenticate``).
    """
    global _ee_initialized
    if _ee_initialized:
        return
    with _EE_INIT_LOCK:
        if _ee_initialized:
            return
        key_path = (os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "").strip()
        init_kw: Dict[str, Any] = {
            "opt_url": "https://earthengine-highvolume.googleapis.com",
            "project": EE_PROJECT,
        }
        if key_path:
            if not Path(key_path).is_file():
                raise FileNotFoundError(
                    f"GOOGLE_APPLICATION_CREDENTIALS={key_path!r} is not a readable file"
                )
            from google.oauth2 import service_account

            ee_scopes = ["https://www.googleapis.com/auth/earthengine"]
            credentials = service_account.Credentials.from_service_account_file(
                key_path, scopes=ee_scopes
            )
            init_kw["credentials"] = credentials
        ee.Initialize(**init_kw)
        _ee_initialized = True


PathLike = Union[str, Path]

@dataclass
class DataConfig:
    tilesize: int = 552
    pad: int = 12
    collection: str = "S2L1C"
    bands: Optional[List[str]] = None
    clear_threshold: float = 0.6
    max_workers: int = 8
    image_cache_dir: Optional[PathLike] = None #If given, will write/read images

    #: Fetch the coarse Sentinel-2 bands on their own grid instead of rendering
    #: them onto the tile's 10 m grid. "off" (the default) reproduces the
    #: all-10 m stack every published model was trained and run on; "60m"
    #: drops B1/B9/B10 to 1/36 of the output pixels; "all" also drops the six
    #: 20 m bands to 1/4. See :meth:`band_scales` for why this is not free.
    native_scale_fetch: str = "off"

    _BAND_IDS: ClassVar[Dict[str, List[str]]] = {
        "S1": ["VV", "VH"],
        "S2L1C": ["B1", "B2", "B3", "B4", "B5", "B6", "B7",
                   "B8A", "B8", "B9", "B10", "B11", "B12"],
        "S2L1C-12band": ["B1", "B2", "B3", "B4", "B5", "B6", "B7",
                          "B8A", "B8", "B9", "B11", "B12"],
        "S2L2A": ["B1", "B2", "B3", "B4", "B5", "B6", "B7",
                  "B8A", "B8", "B9", "B11", "B12"],
        "AlphaEarth": [f"A{x:02d}" for x in range(64)],
    }

    _NDVI_BANDS: ClassVar[Dict[str, str]] = {
        "red": "B4",
        "nir": "B8A"
    }

    #: Ground sample distance of each Sentinel-2 band in the source product.
    #: Band ids are the same across L1C and L2A; L2A simply has no B10.
    _S2_BAND_SCALE_M: ClassVar[Dict[str, int]] = {
        "B1": 60, "B2": 10, "B3": 10, "B4": 10, "B5": 20, "B6": 20,
        "B7": 20, "B8": 10, "B8A": 20, "B9": 60, "B10": 60, "B11": 20,
        "B12": 20,
    }

    _NATIVE_SCALE_CHOICES: ClassVar[Dict[str, frozenset]] = {
        "off": frozenset(),
        "60m": frozenset({60}),
        "all": frozenset({20, 60}),
    }

    def __post_init__(self):
        # argparse-driven callers build this from `getattr(args, name, None)`,
        # so an option they do not expose arrives as None rather than absent.
        if self.native_scale_fetch is None:
            self.native_scale_fetch = "off"
        if self.native_scale_fetch not in self._NATIVE_SCALE_CHOICES:
            raise ValueError(
                f"native_scale_fetch must be one of "
                f"{sorted(self._NATIVE_SCALE_CHOICES)}, got "
                f"{self.native_scale_fetch!r}"
            )

        # Automatically resolve bands if not provided
        if self.bands is None:
            if self.collection not in self._BAND_IDS:
                raise ValueError(f"No band mapping defined for collection "
                                 f"'{self.collection}'")
            self.bands = self._BAND_IDS[self.collection]

        if self.image_cache_dir:
            self.image_cache_dir = Path(self.image_cache_dir)
            self.image_cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def available_collections(cls) -> List[str]:
        """Return the list of supported collection IDs."""
        return list(cls._BAND_IDS.keys())

    def band_scales(self) -> Dict[str, int]:
        """Ground sample distance, in metres, to request for each band.

        With ``native_scale_fetch="off"`` every band is 0, meaning "the tile's
        own grid" -- one request, the historical behaviour. Otherwise the
        coarse Sentinel-2 bands report their source GSD and
        :meth:`GEE_Data_Extractor._request_groups` splits them into a separate,
        much smaller request.

        This is not purely a transport saving, which is why it is opt-in.
        Earth Engine evaluates the whole chain in the projection it is asked
        for, so a 60 m request also evaluates Cloud Score+ at 60 m. `cs_cdf` is
        a 10 m float band, so it reaches that grid through its image pyramid
        -- by default the mean over each 6x6 block -- and is only then compared
        to `clear_threshold`. The set of scenes entering the median can
        therefore differ from the set at the co-located 10 m pixels.

        The band itself does not degrade: B1/B9/B10 are stored on a 60 m grid,
        so a 60 m request is their native projection, where the 10 m request
        was a nearest-neighbour resampling of it. The masking is what changes,
        and `utils/gee_fetch_benchmark.py` measures how much.
        """
        scales = {band: 0 for band in self.bands}
        if not self.collection.startswith("S2"):
            return scales
        wanted = self._NATIVE_SCALE_CHOICES[self.native_scale_fetch]
        for band in self.bands:
            scale = self._S2_BAND_SCALE_M.get(band, 0)
            if scale in wanted:
                scales[band] = scale
        return scales


class GEE_Data_Extractor:
    def __init__(self, start_date: str, end_date: str, config: DataConfig):
        _ensure_earth_engine_initialized()
        self.start_date = str(start_date)
        self.end_date = str(end_date)
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.composite = self._build_composite(start_date, end_date)

    def _build_composite(self, start_date: str, end_date: str):
        """Build the composite image for the configured collection.

        Each branch selects the requested bands before the reducer. Every
        source here carries bands we never ask for -- QA10/QA20/QA60 and the
        unrequested optical bands on Sentinel-2, `angle` on Sentinel-1 -- and
        the reducer has no way to know that, so without the select it composites
        them and `computePixels` discards the result. The select also keeps
        band order pinned to `config.bands` rather than to source order, which
        matters because B8A precedes B8 in the model's stack.
        """
        collection = self.config.collection
        clear_threshold = self.config.clear_threshold
        bands = self.config.bands

        if collection in ['S2L1C', 'S2L1C-12band', 'S2L2A']:
            source = ("COPERNICUS/S2_SR_HARMONIZED" if collection == 'S2L2A'
                      else "COPERNICUS/S2_HARMONIZED")
            s2 = ee.ImageCollection(source)
            csPlus = ee.ImageCollection(
                "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
            QA_BAND = "cs_cdf"
            composite = (
                s2.filterDate(start_date, end_date)
                .select(bands)
                .linkCollection(csPlus, [QA_BAND])
                # select again: linkCollection re-adds cs_cdf, and it must not
                # reach the median.
                .map(lambda img:
                    img.select(bands).updateMask(
                        img.select(QA_BAND).gte(clear_threshold)))
                .median())

        elif collection == 'S1':
            s1 = ee.ImageCollection("COPERNICUS/S1_GRD")
            composite = (
                s1.filterDate(start_date, end_date)
                .filter(ee.Filter.eq('instrumentMode', 'IW'))
                .filter(ee.Filter.listContains(
                    "transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains(
                    "transmitterReceiverPolarisation", "VH"))
                .select(bands)
                .mosaic())

        elif collection == 'AlphaEarth':
            emb = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
            composite = (
                emb.filterDate(start_date, end_date)
                .select(bands)
                .mosaic())

        else:
            raise ValueError(f'Collection {collection} not recognized.')
        return composite

    @retry.Retry(timeout=240)
    def get_tile_data(self, tile: TileType) -> np.ndarray:
        """Download or load cached image data for a tile.

        Inputs:
        - tile: a TileType object
        Outputs:
        - pixels: a numpy array with shape (H, W, bands)
        """
        image_cache_dir = getattr(self.config, "image_cache_dir", None)
        tif_name = f"{self._image_basename(tile)}.tif"

        if image_cache_dir:
            tif_path = image_cache_dir / tif_name
            if tif_path.exists():
                try:
                    return self.load_tile(tif_path)
                except Exception as e:
                    self.logger.warning(
                        f"Failed to load cached tile {tile.key}: {e}")

        tile_geom = ee.Geometry.Rectangle(tile.geometry.bounds)
        out_size = tile.tilesize + 2 * tile.pad

        pixels = self._fetch_pixels(tile, tile_geom, out_size)

        pixels = ensure_tile_shape(pixels, out_size)
        pixels = pixels.astype(np.float32, copy=False)

        if image_cache_dir:
            try:
                self.save_tile(pixels, tile, image_cache_dir)
            except Exception as e:
                self.logger.warning(f"Failed to cache tile {tile.key}: {e}")

        return pixels

    def _image_basename(self, tile: TileType) -> str:
        """Filename stem for a cached or exported image tile.

        Carries `native_scale_fetch` when it is not "off", because a tile
        fetched with the coarse bands on their own grid is a different raster
        from one fetched wholly on the tile grid -- same geometry, different
        pixels -- and the cache has no other way to tell them apart. Without
        this, pointing a `native_scale_fetch="all"` run at the cache a
        production run filled would serve every tile from disk and the two
        runs would agree by construction.

        "off" adds nothing, so every cache written before the option existed
        stays valid. This is the same reasoning as the `552-12` in
        `scripts/pipeline.py::cache_dir`, which records the tile geometry a
        cache was cut to; this records how its pixels were asked for.
        """
        mode = self.config.native_scale_fetch
        tag = "" if mode == "off" else f"_{mode}"
        return (f"{self.config.collection}{tag}_{tile.key}_"
                f"{self.start_date}_{self.end_date}")

    def _request_groups(self, tile: TileType, out_size: int) -> Dict[int, List[str]]:
        """Split the requested bands by the grid each one is fetched on.

        Keyed by integer downsample factor relative to the tile's own
        resolution, so ``{1: [all bands]}`` is the single-request case. A band
        whose factor does not divide ``out_size`` evenly stays on the tile grid:
        the client-side upsample is a plain block repeat, which only
        reconstructs the full grid when the two are exactly nested.
        """
        scales = self.config.band_scales()
        resolution = float(getattr(tile, "resolution", 10.0) or 10.0)

        groups: Dict[int, List[str]] = {}
        for band in self.config.bands:
            scale = scales.get(band, 0)
            factor = max(1, round(scale / resolution)) if scale else 1
            if factor > 1 and out_size % factor:
                self.logger.debug(
                    "Tile %s: %d px does not divide by %d, fetching %s on the "
                    "tile grid", tile.key, out_size, factor, band)
                factor = 1
            groups.setdefault(factor, []).append(band)
        return groups

    def _compute_pixels(self, tile_geom, size: int,
                        bands: List[str]) -> np.ndarray:
        """Fetch ``bands`` from the composite as a ``size`` x ``size`` array."""
        composite_tile = self.composite.select(bands).clipToBoundsAndScale(
            geometry=tile_geom,
            width=size,
            height=size
        )

        pixels = ee.data.computePixels(
            {
                "bandIds": bands,
                "expression": composite_tile,
                "fileFormat": "NUMPY_NDARRAY",
            }
        )

        if isinstance(pixels, np.ndarray):
            if pixels.dtype.fields is not None:
                pixels = np.stack([pixels[band] for band in bands], axis=-1)
        else:
            pixels = np.array(pixels)
        if pixels.ndim == 2:
            pixels = pixels[..., np.newaxis]
        return pixels

    def _fetch_pixels(self, tile: TileType, tile_geom,
                      out_size: int) -> np.ndarray:
        """Fetch all requested bands, assembled on the tile's own grid.

        One ``computePixels`` call per resolution group. The groups are fetched
        in sequence rather than in parallel because `get_tile_data` is itself
        already called from a `max_workers` pool, and nesting would multiply the
        concurrent request count against the Earth Engine quota.
        """
        groups = self._request_groups(tile, out_size)
        if list(groups) == [1]:
            return self._compute_pixels(tile_geom, out_size, self.config.bands)

        position = {band: i for i, band in enumerate(self.config.bands)}
        out = np.empty(
            (out_size, out_size, len(self.config.bands)), dtype=np.float32)

        for factor, bands in sorted(groups.items()):
            size = out_size // factor
            arr = ensure_tile_shape(
                self._compute_pixels(tile_geom, size, bands), size)
            if factor > 1:
                # The coarse grid is exactly nested in the tile grid, so each
                # source pixel covers one factor x factor block. Nearest
                # neighbour is the only resampling that adds no information the
                # band does not have.
                arr = np.repeat(np.repeat(arr, factor, axis=0), factor, axis=1)
            for j, band in enumerate(bands):
                out[..., position[band]] = arr[..., j]

        return out

    def get_tile_data_concurrent(
        self, tiles: List[TileType]) -> List[Optional[np.ndarray]]:
        """
        Download all tile data concurrently.

        Per-tile failures do not abort the whole batch: failed indices are
        collected and retried in a second concurrent pass (helps transient EE
        errors such as user memory limit). Output order matches ``tiles``.
        Entries that still fail after retry are ``None``; an error is logged.
        """
        log = logging.getLogger(__name__)
        if not tiles:
            return []

        n = len(tiles)
        results: List[Optional[np.ndarray]] = [None] * n

        def run_indices(indices: List[int]) -> List[int]:
            failed_local: List[int] = []
            if not indices:
                return failed_local
            with ThreadPoolExecutor(
                max_workers=self.config.max_workers
            ) as executor:
                future_to_i = {
                    executor.submit(self.get_tile_data, tiles[i]): i
                    for i in indices
                }
                for fut in as_completed(future_to_i):
                    i = future_to_i[fut]
                    try:
                        results[i] = fut.result()
                    except Exception as exc:
                        log.warning(
                            "get_tile_data failed for tile %s: %s",
                            tiles[i].key,
                            exc,
                        )
                        failed_local.append(i)
            return failed_local

        failed = run_indices(list(range(n)))
        if failed:
            log.info(
                "Retrying %d failed tile(s) after initial concurrent batch",
                len(failed),
            )
            failed = run_indices(failed)
        if failed:
            sample = [tiles[i].key for i in failed[:5]]
            log.error(
                "get_tile_data still failed for %d tile(s) after retry "
                "(entries will be None). Sample keys: %r",
                len(failed),
                sample,
            )

        return list(results)

    @staticmethod
    def affine_from_tile(tile, width: int, height: int):
        """Construct an EPSG:4326 affine transform from tile metadata."""
        return from_bounds(*tile.geometry.bounds, width, height)

    def save_tile(
        self, pixels: np.ndarray, tile: TileType, outdir: Path,
        product_type: Literal["image", "mask", "logits"] = "image") -> Path:
        """
        Write a tile GeoTIFF in EPSG:4326.

        product_type:
            - "image"  -> satellite imagery
            - "mask"   -> uint8 segmentation mask 
            - "logits" -> float32 model logits 
        """
        if product_type == "mask":
            dtype = "uint8"
            nodata = 2
            suffix = "-msk"
        elif product_type == "logits":
            dtype = "float32"
            nodata = np.nan
            suffix = "-logits"
        else:  
            if self.config.collection[:2] == "S2":
                dtype = "uint16"
            else:
                dtype = "float32"
            nodata = None
            suffix = ""

        pixels = np.moveaxis(pixels.astype(dtype, copy=False), -1, 0)
        bands, height, width = pixels.shape

        transform = self.affine_from_tile(tile, width, height)
        crs = "EPSG:4326"

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": bands,
            "dtype": dtype,
            "crs": crs,
            "transform": transform,
            "compress": "deflate",
            "tiled": True,
        }

        if nodata is not None:
            profile["nodata"] = nodata

        if product_type == "image":
            base = self._image_basename(tile)
        else:
            # Masks and logits are named by the filename contract the
            # downstream stages construct paths from (see pipeline_config), so
            # they stay out of the image cache's fetch-mode tagging.
            base = (
                f"{self.config.collection}_{tile.key}_"
                f"{self.start_date}_{self.end_date}"
            )

        tif_name = f"{base}{suffix}.tif"
        outpath = outdir / tif_name

        with rasterio.open(outpath, "w", **profile) as dst:
            dst.write(pixels)

        return outpath


    def load_tile(self, path: Path) -> np.ndarray:
        """Load a tile’s pixels from GeoTIFF."""
        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)  # (B,H,W)
            arr = np.moveaxis(arr, 0, -1)  # back to (H,W,B)
        return arr
