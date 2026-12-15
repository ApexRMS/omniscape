# PrepMultiprocessing Transformer

## Overview

The PrepMultiprocessing transformer is a preprocessing step that enables spatial parallelization of large Omniscape analyses. It divides the landscape into manageable tiles, pre-processes them with appropriate buffering, and creates a tile manifest that guides the main Omniscape transformer execution.

## Purpose

**Problem:** Large landscape connectivity analyses can take hours or days to complete on a single processor, even with Julia's multi-threading.

**Solution:** Divide the landscape into spatial tiles that can be processed independently across multiple CPU cores, then merge the results. This provides dramatic speedups (2-8× typical) for large rasters.

## When to Use

**Use PrepMultiprocessing when:**

- Raster dimensions are large (typically >3000×3000 pixels)
- Multiple CPU cores are available (4-12 cores recommended)
- Analysis parameters create significant computational load
- Runtime on full extent would be >30 minutes

**Skip PrepMultiprocessing when:**

- Small rasters (<2000×2000 pixels) - overhead exceeds benefits
- Very large radius relative to raster size - tiles can't be independent
- Limited system RAM - tiling won't help if memory-constrained

## How It Works

### 1. Parameter Analysis

The transformer first gathers key analysis parameters:

- **Radius**: Omniscape search radius (pixels) - determines tile overlap requirements
- **Block size**: Omniscape internal block size - affects minimum tile dimensions
- **Available cores**: From `MaximumJobs` setting
- **Parallelization intensity**: User preference (Conservative/Balanced/Aggressive/Auto)
- **Buffer multiplier**: How much overlap between tiles (default: 1.0× radius)

### 2. Tile Configuration Calculation

The transformer calculates optimal tile count using multiple constraints:

**Minimum tile size constraint:**

```python
min_tile_dimension = 7 × block_size
min_tile_dimension_with_buffer = min_tile_dimension + (2 × buffer_pixels)
```

Tiles must be large enough for efficient Omniscape processing after buffering. The 7× multiplier ensures sufficient analysis area within each tile.

**Parallelization intensity constraint:**

```python
Conservative: tile_count = available_cores × 1.0
Balanced:     tile_count = available_cores × 2.0  (default)
Aggressive:   tile_count = available_cores × 4.0
```

More tiles enable better load balancing but increase merging overhead.

**The final tile count is the minimum of all constraints** to ensure tiles are large enough and don't over-parallelize.

### 3. Grid Generation

Creates a spatial grid matching the raster's aspect ratio:

- Calculates grid dimensions (rows × cols) that best match raster aspect ratio
- Ensures even tile distribution across the landscape
- Assigns unique tile IDs (1 to N)
- Masks NoData areas (excluded from processing)

### 4. Tile Pre-processing

For each tile, the transformer:

**Crops the base tile** from resistance and source rasters

**Applies buffering** (if buffer_multiplier > 0):

- Extends tile extent by `buffer_pixels` in all directions
- Uses real overlapping data from adjacent tiles
- Does NOT pad beyond raster boundaries (no artificial values)
- Edge tiles naturally have less buffer at boundaries

**Saves pre-processed tiles** as GeoTIFF files:

- `tile-{N}-resistance.tif`
- `tile-{N}-source.tif` (if source file provided)

### 5. Manifest Creation

Creates `tile_manifest.json` containing:

- Tile count and configuration
- Buffer settings
- File paths for each tile's input rasters
- Original and buffered extents for each tile
- Full raster metadata (CRS, transform, dimensions)

This manifest guides the main transformer's execution and result merging.

## Key Settings

### Parallelization Intensity (TilingOptions datasheet)

- **Auto** (default): Balanced approach, 2× available cores
- **Conservative**: Match core count, larger tiles, less overhead
- **Balanced**: 2× core count, good balance of parallelization and efficiency
- **Aggressive**: 4× core count, maximum parallelization, more overhead

### Buffer Multiplier (TilingOptions datasheet)

Controls tile overlap to prevent edge effects:

- **1.0** (default): Buffer = radius (recommended minimum)
- **>1.0**: More overlap, safer but more redundant computation
- **<1.0**: Less overlap, faster but may have edge artifacts (not recommended)

### Memory (TilingOptions datasheet)

Three settings decide how much memory a run may use and how many Julia threads fit in it:

- **Maximum Memory (GB)**: the most memory the whole run may use, shared between every tile running at the same time. Leave it empty to use 85% of installed RAM. It is never allowed above 85% of installed RAM, and each tile is also held to 85% of the RAM that is free when it starts, so other programs are counted.
- **Memory per Thread**: how the memory each Julia thread needs is worked out.
  - *Fixed* (default): use **RAM per Thread (GB)**. This is how Scenarios created before version 2.10 behave.
  - *Automatic*: estimate it for each tile from its size, the radius, the solver and the outputs requested. If a tile uses more than predicted, the estimate is scaled up for the tiles after it.
- **RAM per Thread (GB)**: the per-thread figure used when Memory per Thread is Fixed (default: 16 GB).

On Linux, a memory limit set through a cgroup (a SLURM `--mem` request, or a Docker or Kubernetes container limit) is used in place of installed RAM wherever it is smaller, because the operating system stops processes that go over it. If Julia is nonetheless killed by the operating system rather than by the watchdog, the error says so.

Omniscape.jl gives every thread its own full-size copy of the cumulative current map (and of the flow potential map, when flow potential or normalized current is requested), plus the memory to solve one moving window. Per-thread memory therefore grows with the size of the tile, and with the radius.

While Julia runs, its real memory use is watched. If it goes over the tile's limit it is stopped before the machine starts swapping, and the tile is retried with half as many threads. A tile that goes over on a single thread fails with a message saying so. On Julia 1.9 or later, Julia's garbage collector is also told the limit (`--heap-size-hint`), so it frees memory more eagerly as it gets close. The Run Log records each tile's estimate, its thread count, and the peak memory it really used, which is a good guide for setting RAM per Thread.

## Output Files

**Scenario directory:**

- `smpGrid-{N}-{size}K.tif` - Spatial tile grid raster (also in core_SpatialMultiprocessing datasheet)

**OmniscapeTiles subdirectory:**

- `tile_manifest.json` - Tile configuration and metadata
- `tile-{N}-resistance.tif` - Pre-cropped resistance for each tile
- `tile-{N}-source.tif` - Pre-cropped source for each tile (if applicable)
- Copy of grid raster

## Performance Considerations

### Speedup Expectations

- **2-4 cores**: 1.5-3× speedup typical
- **6-8 cores**: 3-6× speedup typical
- **12+ cores**: 4-8× speedup typical (diminishing returns due to overhead)

Actual speedup depends on:

- Tile count vs core count
- Raster size relative to tile size
- I/O speed (SSD vs HDD)
- Merging overhead

### Memory Requirements

Each tile's limit: `Maximum Memory ÷ simultaneous_tiles`

Each tile uses: `shared + julia_threads × memory_per_thread` (shared is 0 in Fixed mode)

Julia threads per tile are reduced until the tile fits in its limit. This transformer reports the estimate for the largest tile and warns if even one thread may not fit; the Omniscape transformer applies the limit for real, per tile.

### Radius-to-Raster Ratio

Critical factor for parallelization effectiveness:

- **radius < 10% of raster dimension**: Excellent parallelization
- **radius = 10-25% of raster dimension**: Good parallelization
- **radius = 25-50% of raster dimension**: Limited parallelization
- **radius > 50% of raster dimension**: Minimal or no parallelization

## Execution Workflow

1. **User runs PrepMultiprocessing transformer** - analyzes raster, creates tiles
2. **User runs Omniscape transformer** - automatically detects tiles and enters multiprocessing mode:
   - **Multiprocessing mode**: SyncroSim creates N parallel jobs (one per tile)
   - Each job processes one tile independently with Julia multi-threading
   - Results are automatically merged after all tiles complete
3. **Final outputs** - seamless merged results in output datasheet

The tile manifest path (`Scenario-{ID}/OmniscapeTiles/tile_manifest.json`) is the signal that enables multiprocessing mode.

## Troubleshooting

**"Raster too small for multiprocessing"**

- Raster doesn't meet minimum size requirements for tiling
- Use single-process mode (skip PrepMultiprocessing)

**"Estimated memory per tile exceeds the per tile limit"** or **"MEMORY LIMIT REACHED"**

- Use a higher Parallelization Intensity (more, smaller tiles)
- Reduce MaximumJobs (fewer simultaneous tiles share the memory)
- Raise Maximum Memory (GB) if the machine has room
- In Fixed mode, reduce RAM per Thread (GB) if 16 GB is too conservative, or switch Memory per Thread to Automatic

**Single-core usage despite tiling**

- Radius too large relative to raster size
- Tiles have too much overlap to parallelize effectively
- Reduce radius or use larger raster

**Edge artifacts in results**

- Buffer multiplier too low
- Increase to 1.0 or higher
- Check tile boundaries in output for discontinuities
