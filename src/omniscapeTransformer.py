## omniscape

# Set up -----------------------------------------------------------------------

from osgeo import gdal
import pysyncrosim as ps
import pandas as pd
import sys
import os
import time
import rasterio
from rasterio import Affine
import numpy as np
import subprocess
import signal
import atexit
import re

# Import helper functions
from helperFunctions import (
    load_tile_manifest,
    determine_execution_mode,
    crop_buffer_from_output,
    extend_tile_to_full_extent,
    merge_tile_outputs,
    safe_progress_bar,
    nodata_mask,
    validate_threshold_bands,
    apply_reclass_table,
    apply_resistance_modifier,
    apply_rescaling,
    max_effective_multiplier,
    min_effective_multiplier,
    max_resistance_multiplier,
    resolve_list_option,
    resolve_boolean_option,
    RESCALING_NAMES
)
from memoryFunctions import (
    read_memory_settings,
    system_memory,
    cgroup_memory,
    killed_by_os_for_memory,
    memory_budget,
    estimate_omniscape_memory,
    fixed_memory_estimate,
    plan_threads,
    updated_calibration,
    parallel_config_lines,
    rewrite_parallel_config,
    build_julia_command,
    MemoryWatchdog,
    format_gb,
    describe_estimate
)

# Global variable to track Julia process for cleanup
julia_process = None

def cleanup_julia_process():
    """Kill Julia process and all its children when script exits or is cancelled"""
    global julia_process
    if julia_process is not None:
        try:
            # On Windows, kill the entire process tree including child processes
            if os.name == 'nt':  # Windows
                import psutil
                try:
                    parent = psutil.Process(julia_process.pid)
                    children = parent.children(recursive=True)

                    # Kill children first
                    for child in children:
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass

                    # Then kill parent
                    try:
                        parent.kill()
                    except psutil.NoSuchProcess:
                        pass

                except psutil.NoSuchProcess:
                    pass  # Process already terminated
            else:  # Unix-like systems
                import signal
                try:
                    os.killpg(os.getpgid(julia_process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass  # Process already terminated
        except Exception as e:
            # Best effort cleanup - don't crash if cleanup fails
            pass

# Register cleanup function to run on exit or cancellation
atexit.register(cleanup_julia_process)
if os.name != 'nt':  # Unix-like systems support signal handlers
    signal.signal(signal.SIGTERM, lambda signum, frame: (cleanup_julia_process(), sys.exit(0)))


safe_progress_bar(message="Setting up Scenario", report_type="message")
ps.environment.update_run_log("=== Omniscape Transformer Starting ===")

e = ps.environment._environment()
wrkDir = e.data_directory.item()
ps.environment.update_run_log(f"Working directory: {wrkDir}")

if os.path.exists(wrkDir) == False:
    os.mkdir(wrkDir)

myLibrary = ps.Library()
myScenarioID = e.scenario_id.item()
myScenario = myLibrary.scenarios(myScenarioID)
ps.environment.update_run_log(f"Scenario ID: {myScenarioID}")

# Handle parent scenario (may be NaN in partial libraries during tiling)
if pd.isna(myScenario.parent_id):
    myParentScenario = myScenario  # Use self as parent if no parent exists
else:
    myScenarioParentID = int(myScenario.parent_id)
    myParentScenario = myLibrary.scenarios(sid = myScenarioParentID)

dataPath = os.path.join(wrkDir, "Scenario-" + repr(myScenarioID)) 



# Load input and settings from SyncroSim Library -------------------------------
ps.environment.update_run_log("Loading datasheets...")

requiredData = myScenario.datasheets(name = "omniscape_Required")
requiredDataValidation = myScenario.datasheets(name = "omniscape_Required", show_full_paths=True)
generalOptions = myScenario.datasheets(name = "omniscape_GeneralOptions")
resistanceOptions = myScenario.datasheets(name = "omniscape_ResistanceOptions")
reclassTable = myScenario.datasheets(name = "omniscape_ReclassTable")
condition1 = myScenario.datasheets(name = "omniscape_Condition1")
condition2 = myScenario.datasheets(name = "omniscape_Condition2")
conditionalOptions = myScenario.datasheets(name = "omniscape_ConditionalOptions")
futureConditions = myScenario.datasheets(name = "omniscape_FutureConditions")
outputOptions = myScenario.datasheets(name = "omniscape_OutputOptions")
multiprocessing = myScenario.datasheets(name = "core_Multiprocessing")
tilingOptions = myScenario.datasheets(name = "omniscape_TilingOptions")
juliaConfig = myLibrary.datasheets(name = "core_JlConfig")  # Julia config is now at library level
resistanceModifiers = myScenario.datasheets(name = "omniscape_ResistanceModifiers", show_full_paths=True)
resistanceModifierTable = myScenario.datasheets(name = "omniscape_ResistanceModifierTable")
resistanceModifierOptions = myScenario.datasheets(name = "omniscape_ResistanceModifierOptions")

applyModifier = not resistanceModifiers.empty

# ============================================================================
# LOAD TILE MANIFEST AND DETERMINE EXECUTION MODE
# ============================================================================

# Load tile manifest created by prep transformer
manifest = load_tile_manifest(myScenarioID, wrkDir)

if manifest is None:
    # No tiling - run on full extent (traditional mode)
    ps.environment.update_run_log("No tile manifest found - processing full extent")
    is_tiling = False
    mode = "full_extent"
    tiles_to_process = [None]
else:
    # Tiling enabled - determine execution mode
    ps.environment.update_run_log(f"Tile manifest loaded: {manifest['tile_count']} tiles, buffer={manifest['buffer_pixels']} pixels")

    is_tiling = True
    mode, assigned_tile_id, all_tile_ids = determine_execution_mode(myLibrary, manifest)

    if mode == "multiprocessing":
        # Process only the assigned tile
        tiles_to_process = [assigned_tile_id]
        ps.environment.update_run_log(f"MULTIPROCESSING MODE: This job will process tile {assigned_tile_id} of {manifest['tile_count']}")
        safe_progress_bar(
            message=f"Processing tile {assigned_tile_id}/{manifest['tile_count']}",
            report_type="message"
        )
    else:
        # Loop mode: process all tiles sequentially
        tiles_to_process = all_tile_ids
        ps.environment.update_run_log(f"LOOP MODE: Will process {len(all_tile_ids)} tiles sequentially")
        safe_progress_bar(
            message=f"Processing {len(all_tile_ids)} tiles sequentially",
            report_type="message"
        )

# ============================================================================
# CALCULATE HIERARCHICAL PARALLELIZATION
# ============================================================================

julia_workers_per_tile = 1  # Default: no Julia parallelization
parallel_batch_size = 1     # Default: conservative batch size
concurrent_jobs = 1         # Jobs sharing this machine's memory at the same time

if multiprocessing.EnableMultiprocessing.item() == "Yes":
    total_workers = int(multiprocessing.MaximumJobs.item())

    if is_tiling:
        num_tiles = manifest['tile_count']

        if mode == "loop":
            # Loop mode: tiles run sequentially, each tile gets full Julia parallelism
            # Cap at 8 threads for optimal Julia efficiency
            julia_workers_per_tile = min(total_workers, 8)
            ps.environment.update_run_log(
                f"Loop mode parallelization: {num_tiles} tiles (sequential) × {julia_workers_per_tile} Julia threads/tile"
            )
            ps.environment.update_run_log(
                f"  Strategy: Sequential tile processing with per-tile Julia threading"
            )
        else:
            # Multiprocessing mode: Hierarchical parallelization
            # Prioritize job-level (tile) parallelism over Julia threading
            # Each job uses 1-2 Julia threads to avoid over-subscription
            max_concurrent_jobs = min(num_tiles, total_workers)
            concurrent_jobs = max_concurrent_jobs
            julia_workers_per_tile = max(1, min(total_workers // max_concurrent_jobs, 2))

            ps.environment.update_run_log(
                f"Multiprocessing mode: This job (tile {assigned_tile_id}/{num_tiles}) will use {julia_workers_per_tile} Julia threads"
            )
            ps.environment.update_run_log(
                f"  Strategy: Hierarchical parallelization - job-level (up to {total_workers} concurrent tiles) + light Julia threading"
            )

            # Calculate total thread usage
            import os
            physical_cores = os.cpu_count() or 1
            potential_total_threads = max_concurrent_jobs * julia_workers_per_tile

            ps.environment.update_run_log(
                f"  Total thread usage: {max_concurrent_jobs} concurrent tiles × {julia_workers_per_tile} Julia threads = "
                f"{potential_total_threads} threads (system has {physical_cores} cores)"
            )

            if potential_total_threads > physical_cores * 1.2:
                ps.environment.update_run_log(
                    f"  WARNING: Slight over-subscription ({potential_total_threads} threads > {physical_cores} cores). "
                    f"This may cause minor performance degradation."
                )
    else:
        # Non-tiling mode: use Julia threading for parallelism
        # Cap at 8 threads for optimal Julia efficiency
        julia_workers_per_tile = min(total_workers, 8)
        ps.environment.update_run_log(
            f"Non-tiling parallelization: {julia_workers_per_tile} Julia threads (capped at 8 for efficiency)"
        )
        ps.environment.update_run_log(
            f"  Strategy: Single-job Julia threading (no tiling)"
        )
else:
    # Multiprocessing disabled: single-threaded
    julia_workers_per_tile = 1
    ps.environment.update_run_log("Multiprocessing disabled: single-threaded execution")

# Set parallel_batch_size conservatively (independent of thread count)
# Start at 1 as recommended - can be increased if resources are abundant
# This controls Omniscape's block batching, separate from Julia threading
parallel_batch_size = 1
ps.environment.update_run_log(
    f"Omniscape parallel_batch_size: {parallel_batch_size} (conservative default - controls block batching)"
)

# ============================================================================
# MEMORY BUDGET
# ============================================================================

# How many threads Julia actually gets is settled per tile, inside the tile
# loop, once that tile's raster size is known. What is settled here is how much
# memory this job may use at all: the user's Maximum Memory (or a safe share of
# installed RAM), split between the jobs running at the same time, and never
# more than a safe share of what is free right now. julia_workers_per_tile
# from here on is the number of threads asked for, not the number granted.

try:
    memorySettings = read_memory_settings(tilingOptions)
except ValueError as settingsError:
    sys.exit(str(settingsError))

totalRamBytes, availableRamBytes = system_memory()
memoryBudget = memory_budget(
    memorySettings.max_memory_gb, totalRamBytes, availableRamBytes, concurrent_jobs)

ps.environment.update_run_log(" ")
ps.environment.update_run_log("=" * 70)
ps.environment.update_run_log("MEMORY BUDGET")
ps.environment.update_run_log("=" * 70)
ps.environment.update_run_log(f"Memory per thread: {memorySettings.mode}"
    + (f" ({memorySettings.ram_per_thread_gb:g} GB/thread)" if memorySettings.mode == "Fixed"
       else " (estimated per tile from raster size, radius, solver and outputs)"))
cgroupLimitBytes, _ = cgroup_memory()
if cgroupLimitBytes is not None:
    ps.environment.update_run_log(
        f"  This process is limited to {format_gb(cgroupLimitBytes)} by its Linux cgroup "
        f"(e.g. a SLURM --mem request or a container limit); that is used in place of installed RAM.")
for note in memoryBudget.notes:
    ps.environment.update_run_log(f"  {note}")
ps.environment.update_run_log(
    f"Run limit: {format_gb(memoryBudget.run_limit_bytes)}; "
    f"this job's limit: {format_gb(memoryBudget.job_limit_bytes)}")
if memoryBudget.job_limit_bytes is not None:
    ps.environment.update_run_log(
        "Julia is stopped if it goes over this job's limit, and the tile is retried "
        "with half as many threads.")
ps.environment.update_run_log("=" * 70)
ps.environment.update_run_log(" ")

# Scales the Automatic estimate up after a tile measures more than predicted,
# so later tiles in the same job plan with the correction.
memoryCalibration = 1.0

# Store original resistance path for output datasheet
original_resistance_path = requiredDataValidation.resistanceFile.item()

# ============================================================================
# SET DEFAULT VALUES FOR OPTIONS
# ============================================================================

if generalOptions.sourceFromResistance.item() == "Yes":
   requiredData.sourceFile = pd.Series("None")

if generalOptions.blockSize.empty:
    generalOptions.blockSize = pd.Series(1)

if generalOptions.sourceFromResistance.item() != generalOptions.sourceFromResistance.item():
    generalOptions.sourceFromResistance = pd.Series("No")

if generalOptions.resistanceIsConductance.item() != generalOptions.resistanceIsConductance.item():
    generalOptions.resistanceIsConductance = pd.Series("No")

if generalOptions.rCutoff.item() != generalOptions.rCutoff.item():
    generalOptions.rCutoff = pd.Series("Inf")

if generalOptions.buffer.item() != generalOptions.buffer.item():
    generalOptions.buffer = pd.Series(0)

if generalOptions.sourceThreshold.item() != generalOptions.sourceThreshold.item():
    generalOptions.sourceThreshold = pd.Series(0)

if generalOptions.calcNormalizedCurrent.item() != generalOptions.calcNormalizedCurrent.item():
    generalOptions.calcNormalizedCurrent = pd.Series("No")

if generalOptions.calcFlowPotential.item() != generalOptions.calcFlowPotential.item():
    generalOptions.calcFlowPotential = pd.Series("No")

if generalOptions.allowDifferentProjections.item() != generalOptions.allowDifferentProjections.item():
    generalOptions.allowDifferentProjections = pd.Series("No")

if generalOptions.connectFourNeighborsOnly.item() != generalOptions.connectFourNeighborsOnly.item():
    generalOptions.connectFourNeighborsOnly = pd.Series("No")

if generalOptions.solver.item() != generalOptions.solver.item():
    generalOptions.solver = pd.Series("cg+amg")

if resistanceOptions.reclassifyResistance.empty:
    resistanceOptions.reclassifyResistance = pd.Series("No")

if resistanceOptions.writeReclassifiedResistance.item() != resistanceOptions.writeReclassifiedResistance.item():
    resistanceOptions.writeReclassifiedResistance = pd.Series("Yes")

# Reclassification is applied here, in Python, ahead of the resistance
# modifiers. Omniscape.jl would otherwise do it after everything this script
# hands it, which left the modifiers multiplying land cover class IDs.
applyReclass = (
    not resistanceOptions.empty
    and resistanceOptions.reclassifyResistance.item() == "Yes"
    and not reclassTable.empty
)

# Snapshot the numeric columns now. Nothing downstream may hand the helper a
# frame whose resistanceValue has been rewritten to a string.
reclassTableNumeric = (
    reclassTable[["landCover", "resistanceValue"]].copy()
    if applyReclass else None
)

# Rescaling ------------------------------------------------------------------

# Read before the Yes/No -> true/false replace below, while the List column is
# still its raw value.
rescaling = resolve_list_option(
    resistanceModifierOptions.rescaling.item()
    if not resistanceModifierOptions.empty
    and "rescaling" in resistanceModifierOptions.columns else None,
    RESCALING_NAMES, "Exact")

applyRescaling = applyModifier and rescaling != "Exact"

if conditionalOptions.conditional.empty:
    conditionalOptions.conditional = pd.Series("No")

if conditionalOptions.nConditions.item() != conditionalOptions.nConditions.item():
    conditionalOptions.nConditions = pd.Series(1)

if conditionalOptions.conditional.item() == "No":
    condition1.condition1File = pd.Series("None")
    condition1.condition1Lower = pd.Series("NaN")
    condition1.condition1Upper = pd.Series("NaN")
    condition2.condition2File = pd.Series("None")
    condition2.condition2Lower = pd.Series("NaN")
    condition2.condition2Upper = pd.Series("NaN")

if condition1.comparison1.item() != condition1.comparison1.item():
    condition1.comparison1 = pd.Series("within")

if condition2.comparison2.item() != condition2.comparison2.item():
    condition2.comparison2 = pd.Series("within")

if futureConditions.compareToFuture.empty:
    futureConditions.compareToFuture = pd.Series("none")

if futureConditions.compareToFuture.item() == "none":
    futureConditions.condition1FutureFile = pd.Series("None")
    futureConditions.condition2FutureFile = pd.Series("None")

if outputOptions.writeRawCurrmap.empty:
    outputOptions.writeRawCurrmap = pd.Series("Yes")

if outputOptions.maskNodata.item() != outputOptions.maskNodata.item():
    outputOptions.maskNodata = pd.Series("Yes")

if outputOptions.writeAsTif.item() != outputOptions.writeAsTif.item():
    outputOptions.writeAsTif = pd.Series("Yes")




# Validation -------------------------------------------------------------------

if juliaConfig.ExePath.empty:
    sys.exit("A julia executable is required. Please configure it in Library > Options > Julia Tools.")

if not os.path.isfile(juliaConfig.ExePath.item()):
    sys.exit("The path to the julia executable is not valid or does not exist. Please check Library > Options > Julia Tools.")

if ' ' in juliaConfig.ExePath.item():
    sys.exit("The path to the julia executable may not contain spaces.")

# Cross-platform julia executable validation
julia_path = juliaConfig.ExePath.item()
is_valid_julia = (
    'julia.exe' in julia_path or           # Windows: anywhere in path
    julia_path.endswith('/julia') or       # Linux/Mac: /usr/bin/julia
    julia_path.endswith('\\julia')         # Edge case: Windows with backslash
)

if not is_valid_julia:
    sys.exit(
        "The path to the julia executable must point to 'julia.exe' (Windows) "
        "or 'julia' (Linux/Mac). Current path: " + julia_path
    )

if multiprocessing.EnableMultiprocessing.item() == "Yes":
    if multiprocessing.MaximumJobs.empty or multiprocessing.MaximumJobs.item() < 1:
        sys.exit("'Maximum Jobs' must be at least 1 when multiprocessing is enabled.")

if requiredData.resistanceFile.item() != requiredData.resistanceFile.item():
    sys.exit("'Resistance file' is required.")

resistanceLayer = rasterio.open(requiredDataValidation.resistanceFile[0])

# Only meaningful when the raster already holds resistance. Under
# reclassification it holds land cover class IDs, where 0 ("unclassified") and
# negative fill codes are ordinary; the surface that has to be positive is the
# one built further down, and it is checked there.
if not applyReclass:
    dataRaster = resistanceLayer.read()
    unique = pd.DataFrame(np.unique(dataRaster))
    if (unique[0] <= 0).values.any():
        sys.exit("'Resistance file' may not contain 0 or negative values.")

if requiredData.radius[0] != requiredData.radius[0]:
    sys.exit("'Radius' is required.")

if generalOptions.sourceFromResistance.item() == "No" and requiredData.sourceFile.item() == "None":
    sys.exit("'Source from resistance' was set to 'No', therefore 'Source file' is required.")

if generalOptions.sourceFromResistance.item() == "No" and requiredDataValidation.sourceFile.item() == requiredDataValidation.sourceFile.item():
    resistanceLayer = rasterio.open(requiredDataValidation.resistanceFile.item())
    sourceLayer = rasterio.open(requiredDataValidation.sourceFile.item())
    if resistanceLayer.crs != sourceLayer.crs:
        sys.exit("'Resistance file' and 'Source file' must have the same Coordinate Reference System.")
    if resistanceLayer.bounds != sourceLayer.bounds:
        sys.exit("'Resistance file' and 'Source file' must have the same raster extent.")

if not resistanceOptions.empty:
    if resistanceOptions.reclassifyResistance.item() == "Yes":
        if reclassTable.empty:
            sys.exit("'Reclassify resistance' was set to 'Yes', therefore 'Reclass Table' is required.")
        if reclassTable['landCover'].isnull().values.any():
            sys.exit("'Reclass Table' has NaN values for 'Land cover class'.")
        if reclassTable['resistanceValue'].isnull().values.any():
            sys.exit("'Reclass Table' has NaN values for 'Resistance value'. If necessary, NaN values should be specified as -9999.")
        nonPositive = reclassTable[
            (reclassTable['resistanceValue'] <= 0)
            & (reclassTable['resistanceValue'] != -9999)]
        if not nonPositive.empty:
            sys.exit(
                "'Reclass Table' maps land cover class(es) "
                f"{sorted(nonPositive['landCover'].tolist())} to a resistance value "
                "of 0 or less. Omniscape requires resistance greater than 0; use "
                "-9999 for NoData.")

if not conditionalOptions.empty:
    if conditionalOptions.conditional.item() == "Yes" and conditionalOptions.nConditions.item() == "1" and condition1.condition1File.item() != condition1.condition1File.item():
        sys.exit("'Conditional' was set to 'Yes' and 'Number of conditions' was set to 1, therefore 'Condition 1 file' is required.")
    if conditionalOptions.conditional.item() == "Yes" and conditionalOptions.nConditions.item() == 2 and (condition1.condition1File.item() != condition1.condition1File.item() or condition2.condition2File.item() != condition2.condition2File.item()):
        sys.exit("'Conditional' was set to 'Yes' and 'Number of conditions' was set to 2, therefore 'Condition 1 file' and 'Condition 2 file' are required.")
    if condition1.comparison1.item() == "within" and (condition1.condition1Lower.item() != condition1.condition1Lower.item() or condition1.condition1Upper.item() != condition1.condition1Upper.item()):
        sys.exit("'Comparison 1' was set to 'within', therefore 'Condition 1 lower' and 'Condition 1 upper' are required.")
    if condition2.comparison2.item() == "within" and (condition2.condition2Lower.item() != condition2.condition2Lower.item() or condition2.condition2Upper.item() != condition2.condition2Upper.item()):
        sys.exit("'Comparison 2' was set to 'within', therefore 'Condition 2 lower' and 'Condition 2 upper' are required.")

if not futureConditions.empty:
    if futureConditions.compareToFuture.item() == "1" and futureConditions.condition1FutureFile.item() != futureConditions.condition1FutureFile.item():
        sys.exit("'Compare to future' was set to 1, therefore 'Condition 1 future file' is required.")
    if futureConditions.compareToFuture.item() == "2" and futureConditions.condition2FutureFile.item() != futureConditions.condition2FutureFile.item():
        sys.exit("'Compare to future' was set to 2, therefore 'Condition 2 future file' is required.")
    if futureConditions.compareToFuture.item() == "both" and (futureConditions.condition1FutureFile.item() != futureConditions.condition1FutureFile.item() or futureConditions.condition2FutureFile.item() != futureConditions.condition2FutureFile.item()):
        sys.exit("'Compare to future' was set to 'both', therefore 'Condition 1 future file' and 'Condition 2 future file' are required.")

if applyModifier:
    for _, mod_row in resistanceModifiers.iterrows():
        mod_name = mod_row['Name']
        mod_file = mod_row['modifierFile']
        if not os.path.isfile(mod_file):
            sys.exit(f"Modifier raster '{mod_name}' not found: {mod_file}")
        with rasterio.open(mod_file) as mod_src:
            if mod_src.crs != resistanceLayer.crs:
                sys.exit(f"Modifier raster '{mod_name}' must have the same CRS as 'Resistance file'.")
            if mod_src.res != resistanceLayer.res:
                sys.exit(f"Modifier raster '{mod_name}' resolution {mod_src.res} does not match resistance raster resolution {resistanceLayer.res}.")
            rb = resistanceLayer.bounds
            mb = mod_src.bounds
            if mb.left > rb.left or mb.right < rb.right or mb.bottom > rb.bottom or mb.top < rb.top:
                sys.exit(f"Modifier raster '{mod_name}' does not fully cover the resistance raster extent.")
        use_focal = mod_row.get('useFocalWindow') == "Yes"
        if use_focal:
            if pd.isna(mod_row.get('focalRadius')) or int(mod_row.get('focalRadius')) <= 0:  
                sys.exit(f"'Focal radius' is required for modifier '{mod_name}' when 'Use focal window' is enabled.")
        mod_rows = resistanceModifierTable[resistanceModifierTable['modifier'] == mod_name]
        if mod_rows.empty:
            sys.exit(f"'Modifier Lookup Table' has no rows for modifier '{mod_name}'.")
        # Gaps are allowed here: a pixel in no band keeps a multiplier of 1.0,
        # so a gap reads as "leave this range alone". Overlaps are not, because
        # nothing makes an overlapping pixel's multiplier predictable.
        validate_threshold_bands(
            mod_rows, 'minValue', 'maxValue',
            f"Modifier Lookup Table ({mod_name})", allow_gaps = True)


# Change "Yes" and "No" to "true" and "false" ----------------------------------

generalOptions = generalOptions.replace({'Yes': 'true', 'No': 'false'})
resistanceOptions = resistanceOptions.replace({'Yes': 'true', 'No': 'false'})
conditionalOptions = conditionalOptions.replace({'Yes': 'true', 'No': 'false'})
outputOptions = outputOptions.replace({'Yes': 'true', 'No': 'false'})
multiprocessing = multiprocessing.replace({'Yes': 'true', 'No': 'false'})
resistanceModifiers = resistanceModifiers.replace({'Yes': 'true', 'No': 'false'})
resistanceModifierOptions = resistanceModifierOptions.replace({'Yes': 'true', 'No': 'false'})

isConductance = generalOptions.resistanceIsConductance.item() == "true"

# What the Automatic memory estimate needs to know about the run -------------

memoryFlowPotential = resolve_boolean_option(generalOptions.calcFlowPotential.item(), False)
memoryNormalizedCurrent = resolve_boolean_option(generalOptions.calcNormalizedCurrent.item(), False)
memoryFourNeighbors = resolve_boolean_option(generalOptions.connectFourNeighborsOnly.item(), False)
memorySolver = str(generalOptions.solver.item())
memoryOmniscapeBuffer = int(generalOptions.buffer.item()) if not pd.isna(generalOptions.buffer.item()) else 0

# Condition layers are each a full-size raster. Comparing to the future adds a
# future layer per condition; counting every condition for it overestimates
# slightly when only one is compared, which is the safe direction.
memoryConditionLayers = 0
if resolve_boolean_option(conditionalOptions.conditional.item(), False):
    memoryConditionLayers = int(float(conditionalOptions.nConditions.item()))
    if str(futureConditions.compareToFuture.item()).strip().lower() != "none":
        memoryConditionLayers *= 2


# Keep "multiply resistance" meaning that under conductance ------------------

# Omniscape inverts the surface to conductance after reclassification, so the
# modifiers multiply whatever the reclass table produced. When that is already
# conductance, multiplying by 2 would double conductance - halving resistance,
# the opposite of what 'Resistance multiplier' says. Inverting the multiplier
# keeps the datasheet honest. 1.0 is a fixed point, so the usual case is
# untouched, and the column is validated greater than 0 so this cannot divide
# by zero.
if applyModifier and isConductance:
    resistanceModifierTable = resistanceModifierTable.copy()
    resistanceModifierTable["multiplier"] = 1.0 / resistanceModifierTable["multiplier"]
    ps.environment.update_run_log(
        "'Resistance is conductance' is Yes, so the surface holds conductance. "
        "Resistance multipliers have been inverted (m -> 1/m) so that a multiplier "
        "of 2.0 still doubles resistance rather than doubling conductance.")


# Derive the rescaling bounds --------------------------------------------------

# Every bound comes from the datasheets, never from raster pixels. Tiles run in
# separate OS processes under multiprocessing, so a bound measured from one
# tile's values would differ between tiles and leave seams where they meet.

# totalMaxMultiplier and totalMinMultiplier stay in whatever space the
# datasheets are written in, because apply_rescaling converts them itself.
# totalResistanceMultiplier is the odd one out: Proportional and r_cutoff both
# need a factor expressed in RESISTANCE terms, and neither goes through
# apply_rescaling, so it is converted here where it is derived.

referenceMax = None
referenceMin = None
totalMaxMultiplier = 1.0
totalMinMultiplier = 1.0
totalResistanceMultiplier = 1.0

if applyRescaling:
    if applyReclass:
        # Strict reclassification guarantees every class in the raster has a
        # row, so the table's range IS the surface's range.
        mapped = reclassTableNumeric[
            reclassTableNumeric["resistanceValue"] != -9999]["resistanceValue"]
        if mapped.empty:
            sys.exit(
                "'Rescaling' needs a reference maximum, but every row of the "
                "'Reclass Table' maps to -9999 (NoData). At least one class must "
                "map to a real resistance value.")
        referenceMax = float(mapped.max())
        referenceMin = float(mapped.min())
    else:
        # No reclassification, so the input raster already holds resistance.
        # requiredDataValidation.resistanceFile is the FULL raster in every
        # execution mode, so this stays globally consistent under tiling.
        with rasterio.open(requiredDataValidation.resistanceFile[0]) as refSrc:
            refData = refSrc.read(1)
            refValid = ~nodata_mask(refSrc, refData)
        if not refValid.any():
            sys.exit("'Resistance file' contains no valid data.")
        referenceMax = float(refData[refValid].max())
        referenceMin = float(refData[refValid].min())

    for _, mod_row in resistanceModifiers.iterrows():
        mod_rows = resistanceModifierTable[
            resistanceModifierTable['modifier'] == mod_row['Name']]
        totalMaxMultiplier *= max_effective_multiplier(mod_rows)
        totalMinMultiplier *= min_effective_multiplier(mod_rows)
        totalResistanceMultiplier *= max_resistance_multiplier(
            mod_rows, isConductance)

    ps.environment.update_run_log(
        f"Rescaling: {rescaling}. Reference range [{referenceMin}, {referenceMax}] "
        f"from the {'Reclass Table' if applyReclass else 'Resistance file'}; "
        f"largest combined resistance multiplier {totalResistanceMultiplier}.")

    if rescaling == "Proportional":
        ps.environment.update_run_log(
            f"  Each modifier's multipliers are normalized so its largest becomes "
            f"1.0, which composes to a factor of {1.0 / totalResistanceMultiplier} across "
            "the chain. Every ratio between pixels is preserved, so this is a "
            "change of units: normalized current is unaffected and raw current "
            "moves only in scale.")


# Keep r_cutoff meaning what it meant before any rescaling ---------------------

# r_cutoff is an absolute resistance threshold: Omniscape drops a pixel as a
# source when its resistance exceeds it. Proportional divides the whole surface
# by a constant, which would silently move the cutoff relative to the values it
# is judging, so it is scaled by the same constant to stay put. Cap and Min-max
# are not uniform scalings, so no single correction exists - and both genuinely
# change the surface, so the cutoff keeps its literal meaning there.

effectiveRCutoff = generalOptions.rCutoff.item()

if rescaling == "Proportional" and applyRescaling:
    try:
        rawCutoff = float(effectiveRCutoff)
    except (TypeError, ValueError):
        rawCutoff = float("inf")      # the "Inf" default needs no scaling
    if np.isfinite(rawCutoff):
        effectiveRCutoff = rawCutoff / totalResistanceMultiplier
        ps.environment.update_run_log(
            f"  'R cutoff' scaled {rawCutoff} -> {effectiveRCutoff} to match, so it "
            "still excludes the same pixels it did before rescaling.")



# Prepare for the Omniscape run ------------------------------------------------

safe_progress_bar(message="Preparing for Omniscape run", report_type="message")

# NOTE: reclass_table.txt is no longer written. Omniscape only reads it when
# reclassify_resistance is true, and reclassification now happens here instead,
# ahead of the resistance modifiers - see the tile loop below.


# NOTE: Tiling and buffering are now handled by prepMultiprocessingTransformer
# Pre-cropped and pre-buffered tiles are loaded from the manifest
# This eliminates ~130 lines of complex runtime processing


# ============================================================================
# MAIN EXECUTION: PROCESS TILES OR FULL EXTENT
# ============================================================================

# Prepare Julia executable
jlExe = juliaConfig.ExePath.item()

# ============================================================================
# DETECT JULIA VERSION (Julia 1.12+ needs a threading workaround)
# ============================================================================

# Julia 1.12 starts an extra "interactive" thread by default: `-t N` now means
# N worker threads PLUS one interactive thread. Thread IDs are global across
# pools, so workers get IDs 2..N+1 while Threads.nthreads() still returns N.
# Omniscape.jl allocates its per-thread accumulator arrays sized by nthreads()
# but indexes them by threadid(), so every parallel run on Julia 1.12+ fails
# with a BoundsError (Omniscape.jl issue #165). Passing `-t N,0` disables the
# interactive thread and restores the pre-1.12 behaviour.

def get_julia_version(julia_exe):
    """Return the Julia version as a (major, minor, patch) tuple, or None.

    Runs `julia --version` and parses its output. Returns None if the version
    cannot be determined, in which case the caller should proceed with default
    behaviour rather than failing.
    """
    try:
        result = subprocess.run(
            [julia_exe, "--version"],
            capture_output = True, universal_newlines = True, timeout = 120)
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", result.stdout)
        if match:
            return tuple(int(g) for g in match.groups())
    except Exception as versionError:
        ps.environment.update_run_log(
            "Could not determine the Julia version (" + repr(versionError) + "). "
            "Proceeding with default threading flags.")
    return None

julia_version = get_julia_version(jlExe)

if julia_version is not None:
    ps.environment.update_run_log(
        "Julia version detected: " + ".".join(str(v) for v in julia_version))

julia_112_or_newer = julia_version is not None and julia_version >= (1, 12, 0)

# Storage for tile outputs (for merging in loop mode)
tile_output_paths = {}  # Dict: {output_name: [tile1_path, tile2_path, ...]}

# Process each tile (or single full-extent run if not tiling)
for tile_idx, tile_id in enumerate(tiles_to_process):

    if is_tiling:
        safe_progress_bar(
            message=f"Processing tile {tile_idx+1}/{len(tiles_to_process)}",
            report_type="message"
        )
        ps.environment.update_run_log(f"=== Processing Tile {tile_id} ({tile_idx+1}/{len(tiles_to_process)}) ===")

        # Get tile info from manifest
        tile_info = next(t for t in manifest['tiles'] if t['tile_id'] == tile_id)

        # Load pre-processed tile paths
        resistance_file_path = tile_info['resistance_path']
        source_file_path = tile_info['source_path'] if tile_info['source_path'] else "None"

        # Set project name to tile-specific output directory
        project_name = os.path.join(dataPath, f"omniscape_tile_{tile_id}_output")

        ps.environment.update_run_log(f"[TILE {tile_id}] Resistance: {resistance_file_path}")
        ps.environment.update_run_log(f"[TILE {tile_id}] Source: {source_file_path}")
        ps.environment.update_run_log(f"[TILE {tile_id}] Output dir: {project_name}")
        ps.environment.update_run_log(f"[TILE {tile_id}] Buffered: {tile_info['is_buffered']}")

        # Verify tile files exist
        if not os.path.exists(resistance_file_path):
            sys.exit(f"ERROR: Tile resistance file not found: {resistance_file_path}")

        # Get tile file size to confirm it's not the full raster
        tile_size_mb = os.path.getsize(resistance_file_path) / (1024 * 1024)
        ps.environment.update_run_log(f"[TILE {tile_id}] Resistance file size: {tile_size_mb:.2f} MB")

    else:
        # Full extent mode (no tiling)
        safe_progress_bar(message="Running Omniscape", report_type="message")
        ps.environment.update_run_log("=== Processing Full Extent ===")

        resistance_file_path = requiredDataValidation.resistanceFile.item()
        source_file_path = requiredDataValidation.sourceFile.item() if not pd.isna(requiredDataValidation.sourceFile.item()) else "None"
        project_name = os.path.join(dataPath, "omniscape_outputSpatial")

    # ========================================================================
    # RECLASSIFY RESISTANCE (if configured)
    # ========================================================================

    # This has to precede the modifiers. Reclassification is an exact-equality
    # lookup on nominal land cover class IDs, and multiplying is only defined on
    # a ratio scale, so the lookup must turn class IDs into resistance values
    # before anything scales them. Omniscape.jl would run it afterwards.

    if applyReclass:
        reclass_dir = os.path.join(dataPath, "omniscape_ResistanceReclass")
        os.makedirs(reclass_dir, exist_ok=True)

        reclass_fname_base = f"tile-{tile_id}-reclass" if is_tiling else "reclass"
        reclass_output_path = os.path.join(
            reclass_dir, f"{reclass_fname_base}-resistance.tif")

        resistance_file_path = apply_reclass_table(
            resistance_path=resistance_file_path,
            reclass_table=reclassTableNumeric,
            output_path=reclass_output_path
        )
        ps.environment.update_run_log(
            f"Reclassified resistance → {reclass_output_path}")

    # ========================================================================
    # APPLY RESISTANCE MODIFIER (if configured)
    # ========================================================================

    if applyModifier:
        modifier_dir = os.path.join(dataPath, "omniscape_ResistanceModifier")
        os.makedirs(modifier_dir, exist_ok=True)

        for mod_idx, (_, mod_row) in enumerate(resistanceModifiers.iterrows()):
            fname_base = f"tile-{tile_id}-mod{mod_idx}" if is_tiling else f"mod{mod_idx}"
            mod_output_path = os.path.join(modifier_dir, f"{fname_base}-resistance.tif")

            use_focal = mod_row.get('useFocalWindow') == "true"
            focal_radius = int(mod_row['focalRadius']) if use_focal and not pd.isna(mod_row.get('focalRadius')) else None
            focal_fn_raw = mod_row.get('focalFunction')
            _focal_fn_map = {"0": "mean", "1": "sum", "2": "max", "3": "min"}
            focal_fn = _focal_fn_map.get(str(focal_fn_raw), str(focal_fn_raw).lower()) if use_focal and not pd.isna(focal_fn_raw) else "mean"

            mod_table = resistanceModifierTable[resistanceModifierTable['modifier'] == mod_row['Name']]

            # Proportional folds into the multipliers rather than costing a pass
            # of its own. Normalizing each modifier by its OWN largest resistance
            # multiplier composes to 1/totalResistanceMultiplier across the
            # chain. Pixels matching no band keep default_multiplier, so it
            # carries the same factor or they would escape the division.
            default_multiplier = 1.0
            if rescaling == "Proportional":
                modMax = max_resistance_multiplier(mod_table, isConductance)
                mod_table = mod_table.copy()
                if isConductance:
                    # Dividing resistance by modMax is MULTIPLYING conductance by
                    # it, so the fold flips with the surface. Dividing here would
                    # scale resistance the wrong way by modMax squared.
                    mod_table["multiplier"] = mod_table["multiplier"] * modMax
                    default_multiplier = modMax
                else:
                    mod_table["multiplier"] = mod_table["multiplier"] / modMax
                    default_multiplier = 1.0 / modMax

            resistance_file_path = apply_resistance_modifier(
                resistance_path=resistance_file_path,
                modifier_path=mod_row['modifierFile'],
                modifier_table=mod_table,
                focal_radius=focal_radius,
                focal_function=focal_fn,
                output_path=mod_output_path,
                default_multiplier=default_multiplier
            )
            ps.environment.update_run_log(f"Applied modifier '{mod_row['Name']}' → {mod_output_path}")

    # ========================================================================
    # RESCALE THE MODIFIED SURFACE (Cap and Min-max)
    # ========================================================================

    # Proportional never reaches here - it is a global constant already folded
    # into the multipliers above. Cap and Min-max depend on each pixel's own
    # resistance, so they need a pass of their own.

    if applyRescaling and rescaling != "Proportional":
        rescale_dir = os.path.join(dataPath, "omniscape_ResistanceRescale")
        os.makedirs(rescale_dir, exist_ok=True)

        rescale_fname_base = f"tile-{tile_id}-rescaled" if is_tiling else "rescaled"
        rescale_output_path = os.path.join(
            rescale_dir, f"{rescale_fname_base}-resistance.tif")

        resistance_file_path = apply_rescaling(
            resistance_path=resistance_file_path,
            mode=rescaling,
            output_path=rescale_output_path,
            reference_max=referenceMax,
            reference_min=referenceMin,
            total_max_multiplier=totalMaxMultiplier,
            total_min_multiplier=totalMinMultiplier,
            is_conductance=isConductance
        )
        ps.environment.update_run_log(
            f"Rescaled resistance ({rescaling}) → {rescale_output_path}")

    # ========================================================================
    # VALIDATE THE FINAL RESISTANCE SURFACE
    # ========================================================================

    # Omniscape refuses a surface with non-positive resistance, but it does so
    # with @error and an early return rather than an exception: Julia exits 0,
    # writes nothing, and the run looks successful until the outputs turn up
    # missing. Catching it here turns that into an explanation.

    if applyReclass or applyModifier:
        with rasterio.open(resistance_file_path) as finalSurface:
            finalData = finalSurface.read(1)
            finalValid = ~nodata_mask(finalSurface, finalData)

        if finalValid.any() and finalData[finalValid].min() <= 0:
            context = f"tile {tile_id}" if is_tiling else "the resistance surface"
            sys.exit(
                f"The resistance surface for {context} contains values of 0 or less "
                "after reclassification and resistance modifiers were applied. "
                "Omniscape cannot solve a surface with non-positive resistance.")

    # ========================================================================
    # PLAN THIS TILE'S THREADS AGAINST THE MEMORY BUDGET
    # ========================================================================

    # Done per tile because the Automatic estimate depends on the size of the
    # raster Julia is about to read, and tiles differ in size (edge tiles are
    # smaller, buffered ones larger).

    with rasterio.open(resistance_file_path) as memorySurface:
        memoryRows, memoryCols = memorySurface.height, memorySurface.width

    if memorySettings.mode == "Automatic":
        memoryEstimate = estimate_omniscape_memory(
            memoryRows, memoryCols, requiredData.radius.item(),
            buffer=memoryOmniscapeBuffer,
            solver=memorySolver,
            flow_potential=memoryFlowPotential,
            normalized_current=memoryNormalizedCurrent,
            n_condition_layers=memoryConditionLayers,
            four_neighbors_only=memoryFourNeighbors,
            calibration=memoryCalibration)
    else:
        memoryEstimate = fixed_memory_estimate(memorySettings.ram_per_thread_gb)

    threadPlan = plan_threads(julia_workers_per_tile, memoryEstimate, memoryBudget.job_limit_bytes)
    tile_threads = threadPlan.threads
    tile_label = f"[TILE {tile_id}] " if is_tiling else ""

    ps.environment.update_run_log(
        f"{tile_label}Memory estimate for {memoryCols} x {memoryRows} cells: "
        + describe_estimate(memoryEstimate, memorySettings.mode)
        + (f", calibrated x{memoryCalibration:.2f} from earlier tiles" if memoryCalibration > 1.0 else ""))
    if threadPlan.limited_by_memory:
        ps.environment.update_run_log(
            f"{tile_label}MEMORY CONSTRAINT APPLIED: {julia_workers_per_tile} threads requested, "
            f"{tile_threads} fit in {format_gb(memoryBudget.job_limit_bytes)} "
            f"(estimated {format_gb(threadPlan.estimated_bytes)})")
    else:
        ps.environment.update_run_log(
            f"{tile_label}{tile_threads} thread(s), estimated {format_gb(threadPlan.estimated_bytes)} "
            f"of {format_gb(memoryBudget.job_limit_bytes)}")
    if not threadPlan.fits:
        ps.environment.update_run_log(
            f"{tile_label}WARNING: even one thread is estimated to need "
            f"{format_gb(threadPlan.estimated_bytes)}, more than this job's limit. The run will be "
            f"attempted and stopped if it really goes over. Smaller tiles (a higher "
            f"Parallelization Intensity), a larger Maximum Memory, or fewer jobs at once would help.")

    # ========================================================================
    # GENERATE CONFIG.INI FOR THIS TILE
    # ========================================================================

    ps.environment.update_run_log("Generating config.ini...")

    config_file = open(os.path.join(dataPath, "omniscape_Required", "config.ini"), "w")

    config_file.write(
        "[Required]" + "\n"
        "resistance_file = " + str(resistance_file_path) + "\n"
        "radius = " + repr(requiredData.radius.item()) + "\n"
        "project_name = " + project_name + "\n"
        "source_file = " + str(source_file_path) + "\n"
        "\n"
        "[General Options]" + "\n"
        "block_size = " + repr(generalOptions.blockSize.item()) + "\n"
        "source_from_resistance = " + generalOptions.sourceFromResistance.item() + "\n"
        "resistance_is_conductance = " + generalOptions.resistanceIsConductance.item() + "\n"
        "r_cutoff = " + repr(effectiveRCutoff) + "\n"
        "buffer = " + repr(generalOptions.buffer.item()) + "\n"
        "source_threshold = " + repr(generalOptions.sourceThreshold.item()) + "\n"
        "calc_normalized_current = " + generalOptions.calcNormalizedCurrent.item() + "\n"
        "calc_flow_potential = " + generalOptions.calcFlowPotential.item() + "\n"
        "allow_different_projections = " + generalOptions.allowDifferentProjections.item() + "\n"
        "connect_four_neighbors_only = " + generalOptions.connectFourNeighborsOnly.item() + "\n"
        "solver = " + generalOptions.solver.item() + "\n"
    )

    # Threading lines for General Options. Kept to these lines alone so a retry
    # with fewer threads can rewrite them without regenerating the whole file.
    config_file.write(parallel_config_lines(tile_threads, parallel_batch_size))
    ps.environment.update_run_log(
        "Omniscape config: " + parallel_config_lines(tile_threads, parallel_batch_size).strip().replace("\n", ", "))

    config_file.write(
        "\n"
        "[Resistance Reclassification]" + "\n"
        # Reclassification already happened, above, before the modifiers ran.
        # reclass_table is left empty rather than pointed at a file because
        # Omniscape warns whenever a table is supplied with reclassification
        # switched off.
        "reclassify_resistance = false" + "\n"
        "reclass_table = " + "\n"
        "write_reclassified_resistance = false" + "\n"
        "\n"
        "[Conditional Connectivity]" + "\n"
        "conditional = " + conditionalOptions.conditional.item() + "\n"
        "n_conditions = " + repr(conditionalOptions.nConditions.item()) + "\n"
        "condition1_file = " + condition1.condition1File.item() + "\n"
        "comparison1 = " + condition1.comparison1.item() + "\n"
        "condition1_lower = " + condition1.condition1Lower.item() + "\n"
        "condition1_upper = " + condition1.condition1Upper.item() + "\n"
        "condition2_file = " + condition2.condition2File.item() + "\n"
        "comparison2 = " + condition2.comparison2.item() + "\n"
        "condition2_lower = " + condition2.condition2Lower.item() + "\n"
        "condition2_upper = " + condition2.condition2Upper.item() + "\n"
        "compare_to_future = " + futureConditions.compareToFuture.item() + "\n"
        "condition1_future_file = " + futureConditions.condition1FutureFile.item() + "\n"
        "condition2_future_file = " + futureConditions.condition2FutureFile.item() + "\n"
        "\n"
        "[Output Options]" + "\n"
        "write_raw_currmap = " + outputOptions.writeRawCurrmap.item() + "\n"
        "mask_nodata = " + outputOptions.maskNodata.item() + "\n"
        "write_as_tif = " + outputOptions.writeAsTif.item() + "\n"
        "\n"
    )
    config_file.close()

    # ========================================================================
    # GENERATE JULIA SCRIPT
    # ========================================================================

    julia_file = open(os.path.join(dataPath, "omniscape_Required", "runOmniscape.jl"), "w")
    julia_file.write(
        "cd(raw\"" + os.path.join(dataPath, "omniscape_Required") + "\")" + "\n"
        "\n"
        "using Pkg; Pkg.add(name=\"GDAL\"); Pkg.add(name=\"Omniscape\")" + "\n"
        "using Omniscape" + "\n"
        "\n"
        "run_omniscape(\"config.ini\")"
    )
    julia_file.close()

    # ========================================================================
    # RUN JULIA
    # ========================================================================

    runFile = os.path.join(dataPath, "omniscape_Required", "runOmniscape.jl")

    # ========================================================================
    # CONFIGURE AND RUN JULIA, WITHIN THE MEMORY LIMIT
    # ========================================================================

    # Julia threads handle parallelization, while parallel_batch_size controls
    # block batching. A watchdog follows Julia's real memory use for the whole
    # run and stops it the moment it goes over this job's limit, before the
    # machine starts swapping. A run stopped that way is retried with half as
    # many threads, since each thread carries its own full-size copy of the
    # output maps; one stopped on a single thread cannot shrink further and fails.

    configPath = os.path.join(dataPath, "omniscape_Required", "config.ini")

    if julia_112_or_newer and tile_threads > 1:
        ps.environment.update_run_log(
            f"Julia {'.'.join(str(v) for v in julia_version)} detected: disabling the "
            f"interactive thread (-t {tile_threads},0) to work around a known "
            f"Omniscape.jl parallelism bug on Julia 1.12+ "
            f"(github.com/Circuitscape/Omniscape.jl/issues/165)"
        )

    while True:
        runOmniscape = build_julia_command(
            jlExe, runFile, tile_threads, julia_version, memoryBudget.job_limit_bytes)

        ps.environment.update_run_log(
            f"Julia threads: {tile_threads}" + (" (single-threaded)" if tile_threads == 1 else ""))
        ps.environment.update_run_log(f"Executing: {' '.join(runOmniscape)}")
        ps.environment.update_run_log(">>> Starting Omniscape.jl <<<")

        start_time = time.time()

        # Use subprocess.Popen instead of os.system for proper process management
        # This allows us to kill Julia and all its child processes if the job is cancelled
        # start_new_session=True on Unix isolates the process in its own session/process group
        # This prevents os.killpg() from accidentally killing the parent transformer process
        julia_process = subprocess.Popen(
            runOmniscape,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            start_new_session=(os.name != 'nt')
        )

        with MemoryWatchdog(julia_process.pid, memoryBudget.job_limit_bytes) as watchdog:
            # Stream output to SyncroSim log in real-time
            for line in julia_process.stdout:
                stripped_line = line.rstrip()
                if stripped_line:  # Only log non-empty lines
                    ps.environment.update_run_log(stripped_line)

            # Wait for process to complete and get exit code
            exit_code = julia_process.wait()
        julia_process = None  # Clear the global reference after completion

        elapsed_time = time.time() - start_time

        ps.environment.update_run_log(f">>> Completed with exit code: {exit_code} (took {elapsed_time:.1f}s) <<<")
        if watchdog.available:
            ps.environment.update_run_log(
                f"{tile_label}Peak memory measured: {format_gb(watchdog.peak_bytes)} "
                f"(estimated {format_gb(threadPlan.estimated_bytes)}, limit {format_gb(memoryBudget.job_limit_bytes)})")
        else:
            ps.environment.update_run_log(
                "WARNING: psutil is not available, so Julia's memory use was not watched.")

        if not watchdog.exceeded:
            break

        ps.environment.update_run_log(
            f"{tile_label}MEMORY LIMIT REACHED: Julia went over {format_gb(memoryBudget.job_limit_bytes)} "
            f"with {tile_threads} thread(s) and was stopped.")
        if tile_threads == 1:
            sys.exit(
                f"Omniscape.jl needed more than this job's memory limit of "
                f"{format_gb(memoryBudget.job_limit_bytes)} even on a single thread"
                + (f" (tile {tile_id})" if is_tiling else "") + ". "
                "Raise 'Maximum Memory (GB)' in Tiling Options if this machine has room, run fewer "
                "jobs at once, or split the landscape into more, smaller tiles with "
                "'0 - Prepare Spatial Tiling' (a higher Parallelization Intensity).")

        # The estimate was too low for these inputs: carry that into later tiles.
        if memorySettings.mode == "Automatic":
            memoryCalibration = updated_calibration(
                memoryCalibration, watchdog.peak_bytes,
                memoryEstimate.shared_bytes + tile_threads * memoryEstimate.per_thread_bytes)

        tile_threads = max(1, tile_threads // 2)
        ps.environment.update_run_log(f"{tile_label}Retrying with {tile_threads} thread(s).")
        with open(configPath) as config_in:
            config_text = config_in.read()
        with open(configPath, "w") as config_out:
            config_out.write(rewrite_parallel_config(config_text, tile_threads, parallel_batch_size))

    if exit_code != 0:
        failure_message = f"Omniscape.jl failed with exit code {exit_code}."
        if killed_by_os_for_memory(exit_code):
            # SIGKILL that the watchdog did not send is almost always the
            # kernel's out-of-memory killer, or a scheduler enforcing --mem.
            failure_message += (
                f" Julia was killed by the operating system (SIGKILL)"
                + (f" at {format_gb(watchdog.peak_bytes)}" if watchdog.peak_bytes else "")
                + f", most likely for running out of memory "
                f"before reaching this job's limit of {format_gb(memoryBudget.job_limit_bytes)}. "
                f"Set 'Maximum Memory (GB)' in Tiling Options below what this machine or job "
                f"allocation really has.")
        elif julia_112_or_newer:
            # The -t N,0 workaround should prevent the known Julia 1.12+
            # parallelism bug, but if the failure persists, tell the user what
            # is going on rather than leaving only a Julia stack trace.
            failure_message += (
                f" NOTE: You are running Julia "
                f"{'.'.join(str(v) for v in julia_version)}. Omniscape.jl has a "
                f"known parallelism bug on Julia 1.12+. If the problem persists, Julia 1.10 "
                f"LTS or 1.11 is recommended.")
        sys.exit(failure_message)

    # Feed what this tile really used into the estimate for the tiles after it.
    if memorySettings.mode == "Automatic" and watchdog.available:
        predicted = memoryEstimate.shared_bytes + tile_threads * memoryEstimate.per_thread_bytes
        newCalibration = updated_calibration(memoryCalibration, watchdog.peak_bytes, predicted)
        if newCalibration > memoryCalibration:
            ps.environment.update_run_log(
                f"{tile_label}Measured more than estimated; later tiles will plan with the "
                f"estimate scaled x{newCalibration:.2f}.")
            memoryCalibration = newCalibration

    # ========================================================================
    # POST-PROCESS TILE OUTPUTS
    # ========================================================================

    if is_tiling:
        tile_output_dir = os.path.join(dataPath, f"omniscape_tile_{tile_id}_output")

        # Remove buffer if tiles were buffered
        if tile_info['is_buffered']:
            ps.environment.update_run_log(f"Removing {manifest['buffer_pixels']}-pixel buffer from tile outputs...")

            output_files = ['cum_currmap.tif', 'normalized_cum_currmap.tif', 'flow_potential.tif']

            for output_file in output_files:
                buffered_path = os.path.join(tile_output_dir, output_file)

                if os.path.exists(buffered_path):
                    cropped_path = buffered_path.replace('.tif', '_cropped.tif')

                    crop_buffer_from_output(
                        buffered_path,
                        cropped_path,
                        tile_info['original_extent'],
                        manifest['buffer_pixels'],
                        tile_info.get('buffered_extent')
                    )

                    os.remove(buffered_path)
                    os.rename(cropped_path, buffered_path)
                    ps.environment.update_run_log(f"  Removed buffer from {output_file}")

            if applyReclass:
                reclass_path = os.path.join(
                    dataPath, "omniscape_ResistanceReclass",
                    f"tile-{tile_id}-reclass-resistance.tif"
                )
                if os.path.exists(reclass_path):
                    cropped_path = reclass_path.replace('.tif', '_cropped.tif')
                    crop_buffer_from_output(
                        reclass_path,
                        cropped_path,
                        tile_info['original_extent'],
                        manifest['buffer_pixels'],
                        tile_info.get('buffered_extent')
                    )
                    os.remove(reclass_path)
                    os.rename(cropped_path, reclass_path)
                    ps.environment.update_run_log("  Removed buffer from reclassified resistance tile")

            if applyRescaling and rescaling != "Proportional":
                rescale_path = os.path.join(
                    dataPath, "omniscape_ResistanceRescale",
                    f"tile-{tile_id}-rescaled-resistance.tif"
                )
                if os.path.exists(rescale_path):
                    cropped_path = rescale_path.replace('.tif', '_cropped.tif')
                    crop_buffer_from_output(
                        rescale_path,
                        cropped_path,
                        tile_info['original_extent'],
                        manifest['buffer_pixels'],
                        tile_info.get('buffered_extent')
                    )
                    os.remove(rescale_path)
                    os.rename(cropped_path, rescale_path)
                    ps.environment.update_run_log("  Removed buffer from rescaled resistance tile")

            if applyModifier:
                for mod_idx in range(len(resistanceModifiers)):
                    mod_path = os.path.join(
                        dataPath, "omniscape_ResistanceModifier",
                        f"tile-{tile_id}-mod{mod_idx}-resistance.tif"
                    )
                    if os.path.exists(mod_path):
                        cropped_path = mod_path.replace('.tif', '_cropped.tif')
                        crop_buffer_from_output(
                            mod_path,
                            cropped_path,
                            tile_info['original_extent'],
                            manifest['buffer_pixels'],
                            tile_info.get('buffered_extent')
                        )
                        os.remove(mod_path)
                        os.rename(cropped_path, mod_path)
                        ps.environment.update_run_log(f"  Removed buffer from modifier tile mod{mod_idx}")

        # Handle mode-specific post-processing
        if mode == "multiprocessing":
            # Extend tiles to full extent for SyncroSim merging
            ps.environment.update_run_log("Extending tile outputs to full extent for SyncroSim merging...")

            full_extent_info = manifest['full_extent']
            full_transform = Affine(*full_extent_info['transform'])

            output_files = ['cum_currmap.tif', 'normalized_cum_currmap.tif', 'flow_potential.tif']

            for output_file in output_files:
                tile_path = os.path.join(tile_output_dir, output_file)

                if os.path.exists(tile_path):
                    extended_path = tile_path.replace('.tif', '_extended.tif')

                    extend_tile_to_full_extent(
                        tile_path,
                        extended_path,
                        (full_extent_info['width'], full_extent_info['height']),
                        full_transform,
                        full_extent_info['crs']
                    )

                    os.remove(tile_path)
                    os.rename(extended_path, tile_path)
                    ps.environment.update_run_log(f"  Extended {output_file} to full extent")

            # The reclassified surface lives outside tile_output_dir, but it is
            # registered as an output, so it needs the same treatment.
            if applyReclass:
                reclass_path = os.path.join(
                    dataPath, "omniscape_ResistanceReclass",
                    f"tile-{tile_id}-reclass-resistance.tif"
                )
                if os.path.exists(reclass_path):
                    extended_path = reclass_path.replace('.tif', '_extended.tif')

                    extend_tile_to_full_extent(
                        reclass_path,
                        extended_path,
                        (full_extent_info['width'], full_extent_info['height']),
                        full_transform,
                        full_extent_info['crs']
                    )

                    os.remove(reclass_path)
                    os.rename(extended_path, reclass_path)
                    ps.environment.update_run_log("  Extended reclassified resistance to full extent")

            if applyRescaling and rescaling != "Proportional":
                rescale_path = os.path.join(
                    dataPath, "omniscape_ResistanceRescale",
                    f"tile-{tile_id}-rescaled-resistance.tif"
                )
                if os.path.exists(rescale_path):
                    extended_path = rescale_path.replace('.tif', '_extended.tif')

                    extend_tile_to_full_extent(
                        rescale_path,
                        extended_path,
                        (full_extent_info['width'], full_extent_info['height']),
                        full_transform,
                        full_extent_info['crs']
                    )

                    os.remove(rescale_path)
                    os.rename(extended_path, rescale_path)
                    ps.environment.update_run_log("  Extended rescaled resistance to full extent")

        else:  # Loop mode
            # Collect tile outputs for later merging
            ps.environment.update_run_log(f"Collecting tile {tile_id} outputs for merging...")

            output_files = ['cum_currmap.tif', 'normalized_cum_currmap.tif', 'flow_potential.tif']

            for output_file in output_files:
                tile_path = os.path.join(tile_output_dir, output_file)

                if os.path.exists(tile_path):
                    if output_file not in tile_output_paths:
                        tile_output_paths[output_file] = []
                    tile_output_paths[output_file].append(tile_path)

# ============================================================================
# MERGE TILES IN LOOP MODE
# ============================================================================

if is_tiling and mode == "loop":
    safe_progress_bar(message="Merging tile outputs", report_type="message")
    ps.environment.update_run_log("=== Merging Tile Outputs ===")

    # Create final output directory
    final_output_dir = os.path.join(dataPath, "omniscape_outputSpatial")
    os.makedirs(final_output_dir, exist_ok=True)

    # Merge each output type
    full_extent_info = manifest['full_extent']

    for output_name, tile_paths in tile_output_paths.items():
        final_path = os.path.join(final_output_dir, output_name)

        ps.environment.update_run_log(f"Merging {len(tile_paths)} tiles for {output_name}...")

        merge_tile_outputs(tile_paths, final_path, full_extent_info)

        ps.environment.update_run_log(f"  Created merged output: {output_name}")

    ps.environment.update_run_log("=== Tile Merging Complete ===")

# ============================================================================
# HANDLE NON-TILING MODE OUTPUT LOCATION
# ============================================================================

# In multiprocessing mode, outputs are already in correct location (extended to full extent)
# In non-tiling mode, outputs are already in omniscape_outputSpatial
# In loop mode, outputs have been merged to omniscape_outputSpatial
# So no additional copying needed!



# ============================================================================
# CREATE OUTPUT DATASHEETS
# ============================================================================

ps.environment.update_run_log("Creating output datasheets...")

myOutput = myScenario.datasheets(name = "omniscape_outputSpatial")

# Determine output directory based on execution mode
if is_tiling and mode == "multiprocessing":
    # Multiprocessing mode: outputs in tile-specific directory (extended to full extent)
    output_dir = os.path.join(dataPath, f"omniscape_tile_{tiles_to_process[0]}_output")
else:
    # Non-tiling or loop mode: outputs in standard directory
    output_dir = os.path.join(dataPath, "omniscape_outputSpatial")

ps.environment.update_run_log(f"Output directory: {output_dir}")

# Add outputs to datasheet
if outputOptions.writeRawCurrmap.item() == "true":
    cum_currmap_path = os.path.join(output_dir, "cum_currmap.tif")
    if os.path.exists(cum_currmap_path):
        myOutput.cumCurrmap = pd.Series(cum_currmap_path)
        ps.environment.update_run_log(f"  Added cumCurrmap output")
    else:
        ps.environment.update_run_log(f"  Warning: cum_currmap.tif not found")

if generalOptions.calcFlowPotential.item() == "true":
    flow_potential_path = os.path.join(output_dir, "flow_potential.tif")
    if os.path.exists(flow_potential_path):
        myOutput.flowPotential = pd.Series(flow_potential_path)
        ps.environment.update_run_log(f"  Added flowPotential output")
    else:
        ps.environment.update_run_log(f"  Warning: flow_potential.tif not found")

if generalOptions.calcNormalizedCurrent.item() == "true":
    normalized_path = os.path.join(output_dir, "normalized_cum_currmap.tif")
    if os.path.exists(normalized_path):
        myOutput.normalizedCumCurrmap = pd.Series(normalized_path)
        ps.environment.update_run_log(f"  Added normalizedCumCurrmap output")
    else:
        ps.environment.update_run_log(f"  Warning: normalized_cum_currmap.tif not found")

# Check for classified resistance
# Reclassification now happens in Python, before the modifiers, so Omniscape.jl
# no longer writes classified_resistance.tif and these paths are ours.
if applyReclass and resistanceOptions.writeReclassifiedResistance.item() == "true":
    reclass_dir = os.path.join(dataPath, "omniscape_ResistanceReclass")

    if is_tiling and mode == "loop":
        tile_reclass_paths = [
            os.path.join(reclass_dir, f"tile-{tid}-reclass-resistance.tif")
            for tid in tiles_to_process
        ]
        tile_reclass_paths = [tp for tp in tile_reclass_paths if os.path.exists(tp)]
        if tile_reclass_paths:
            merged_reclass_path = os.path.join(reclass_dir, "resistance-reclassified.tif")
            merge_tile_outputs(tile_reclass_paths, merged_reclass_path, manifest['full_extent'])
            myOutput.classifiedResistance = pd.Series(merged_reclass_path)
            ps.environment.update_run_log("  Added classifiedResistance output (merged tiles)")
        else:
            ps.environment.update_run_log(
                "  Warning: no reclassified resistance tiles found to merge")

    elif is_tiling:
        # Multiprocessing: one tile per job, already extended to the full extent
        # so SyncroSim can merge the jobs together.
        tile_reclass_path = os.path.join(
            reclass_dir, f"tile-{tiles_to_process[0]}-reclass-resistance.tif")
        if os.path.exists(tile_reclass_path):
            myOutput.classifiedResistance = pd.Series(tile_reclass_path)
            ps.environment.update_run_log("  Added classifiedResistance output (tile, full extent)")

    else:
        reclass_path = os.path.join(reclass_dir, "reclass-resistance.tif")
        if os.path.exists(reclass_path):
            myOutput.classifiedResistance = pd.Series(reclass_path)
            ps.environment.update_run_log("  Added classifiedResistance output (reclassified)")

elif is_tiling and mode == "multiprocessing":
    # In multiprocessing/tiling mode, skip adding classifiedResistance
    # (the full-extent resistance raster may have Byte data type that SyncroSim merger can't handle)
    ps.environment.update_run_log(f"  Skipping classifiedResistance in multiprocessing mode")
else:
    # Reclassification off: add the raster the user supplied as fallback
    myOutput.classifiedResistance = pd.Series(original_resistance_path)
    ps.environment.update_run_log(f"  Added classifiedResistance output (original)")



write_modified = (
    applyModifier
    and not resistanceModifierOptions.empty
    and resistanceModifierOptions.writeModifiedResistance.item() == "true"
)
if write_modified:
    # Cap and Min-max write a surface of their own after the modifier chain, so
    # the reported raster is that one rather than the last modifier's output.
    # Proportional folds into the multipliers, so the last modifier's output is
    # already rescaled.
    if applyRescaling and rescaling != "Proportional":
        modified_dir = os.path.join(dataPath, "omniscape_ResistanceRescale")
        tile_mod_name = "tile-{tid}-rescaled-resistance.tif"
        flat_mod_name = "rescaled-resistance.tif"
        merged_mod_name = "resistance-rescaled.tif"
    else:
        last_mod_idx = len(resistanceModifiers) - 1
        modified_dir = os.path.join(dataPath, "omniscape_ResistanceModifier")
        tile_mod_name = "tile-{tid}-mod" + str(last_mod_idx) + "-resistance.tif"
        flat_mod_name = f"mod{last_mod_idx}-resistance.tif"
        merged_mod_name = "resistance-modified.tif"

    if is_tiling and mode == "loop":
        tile_mod_paths = [
            os.path.join(modified_dir, tile_mod_name.format(tid=tid))
            for tid in tiles_to_process
        ]
        tile_mod_paths = [tp for tp in tile_mod_paths if os.path.exists(tp)]
        if tile_mod_paths:
            merged_mod_path = os.path.join(modified_dir, merged_mod_name)
            merge_tile_outputs(tile_mod_paths, merged_mod_path, manifest['full_extent'])
            myOutput.modifiedResistance = pd.Series(merged_mod_path)
            ps.environment.update_run_log("  Added modifiedResistance output (merged tiles)")
        else:
            ps.environment.update_run_log(
                "  Warning: no modified resistance tiles found to merge")
    elif is_tiling:
        ps.environment.update_run_log(
            "  Deferring modifiedResistance merge until tile aggregation is complete"
        )
    else:
        mod_path = os.path.join(modified_dir, flat_mod_name)
        if os.path.exists(mod_path):
            myOutput.modifiedResistance = pd.Series(mod_path)
            ps.environment.update_run_log("  Added modifiedResistance output")

# Save outputs to SyncroSim ---------------------------------------------------------------------

ps.environment.update_run_log("Saving outputs to SyncroSim datasheet...")
myParentScenario.save_datasheet(name = "omniscape_outputSpatial", data = myOutput)
ps.environment.update_run_log("=== Omniscape Transformer Completed Successfully ===")
safe_progress_bar(message="Scenario complete", report_type="message")


