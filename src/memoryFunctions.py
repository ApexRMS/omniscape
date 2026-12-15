## omniscape - memory planning and enforcement for Omniscape.jl runs
#
# Everything that decides how much memory a Julia run may use, how many
# threads fit in it, and what happens when a run goes over, lives here so the
# Omniscape and Prepare Spatial Tiling transformers make the same decisions.
#
# Deliberately free of pysyncrosim, rasterio and GDAL so it can be unit tested
# anywhere. psutil is optional: without it the limits fall back to what the
# user set, and the watchdog is a no-op that says so.

import os
import re
import threading
from collections import namedtuple

try:
    import psutil
except ImportError:  # pragma: no cover - psutil ships in the package's conda environment
    psutil = None


GIB = 1024 ** 3
MIB = 1024 ** 2

# --- Settings ---------------------------------------------------------------

MEMORY_MODE_NAMES = {0: "Fixed", 1: "Automatic"}
DEFAULT_MEMORY_MODE = "Fixed"        # what Scenarios created before 2.10 did
DEFAULT_RAM_PER_THREAD_GB = 16.0

# Never plan to use more than this share of the machine's RAM, whatever the
# user asks for. The rest is left for the operating system, SyncroSim, Python
# and anything else running. Without it, a limit equal to the installed RAM
# would push the machine into swapping, which is the failure this whole module
# exists to prevent.
SAFE_FRACTION_OF_RAM = 0.85

# --- Automatic estimate -----------------------------------------------------
#
# Omniscape.jl's memory has three parts:
#
#   1. Per thread, full size. Every thread keeps its own copy of the cumulative
#      current map, the size of the whole raster (or tile), so threads never
#      write to the same array. Flow potential needs a second one, and
#      normalized current needs flow potential.
#      (github.com/Circuitscape/Omniscape.jl/issues/95)
#   2. Per thread, per window. Each moving-window solve builds a circuit for
#      the window: a sparse graph Laplacian with about nine entries per cell
#      (eight neighbours plus the diagonal), the solver's own structures (the
#      AMG hierarchy for cg+amg, the Cholesky factor for cholmod) and a handful
#      of vectors. CHOLMOD's factor fills in far more than AMG does.
#   3. Shared, once per run. The Julia runtime and compiled packages (and the
#      Pkg.add the run script performs), the resistance surface - which is
#      briefly held up to three times while it is read, transposed and
#      converted to Float64 - the source and condition layers, and the summed
#      output maps.
#
# The per-cell figures below are deliberately on the high side, and the whole
# estimate is multiplied by AUTO_SAFETY_FACTOR to cover the garbage that
# Julia's collector lets build up between collections. The watchdog is the
# real guarantee; the estimate only has to be close enough to pick a sensible
# thread count.

BYTES_PER_CELL = 8                   # Omniscape.jl's default precision is Float64
JULIA_BASE_OVERHEAD_GB = 2.0
BYTES_PER_WINDOW_NODE = {
    "cg+amg": 2 * 1024,
    "cholmod": 6 * 1024,
}
FOUR_NEIGHBOUR_WINDOW_SCALE = 0.6    # five Laplacian entries per cell instead of nine
AUTO_SAFETY_FACTOR = 1.5
SHARED_RASTERS_ALWAYS = 6            # resistance x3 while reading, source, summed current, write buffer

# --- Enforcement ------------------------------------------------------------

HEAP_HINT_FRACTION = 0.8             # GC target, leaving room for memory the GC does not manage
WATCHDOG_INTERVAL_SECONDS = 0.5


MemorySettings = namedtuple("MemorySettings", "mode ram_per_thread_gb max_memory_gb")
MemoryEstimate = namedtuple("MemoryEstimate", "per_thread_bytes shared_bytes")
MemoryBudget = namedtuple("MemoryBudget", "run_limit_bytes job_limit_bytes notes")
ThreadPlan = namedtuple("ThreadPlan", "threads estimated_bytes fits limited_by_memory")


# ============================================================================
# READING SETTINGS
# ============================================================================

def _cell(table, column):
    """Return a single-row datasheet's value, or None when it is empty or missing."""
    if table is None or getattr(table, "empty", True) or column not in table.columns:
        return None
    value = table[column].iloc[0]
    if value is None or value != value:            # None or NaN
        return None
    return value


def resolve_memory_mode(value):
    """Read the 'Memory per Thread' List column from its ID or its display name."""
    if value is None or value != value:
        return DEFAULT_MEMORY_MODE
    try:
        return MEMORY_MODE_NAMES[int(value)]
    except (ValueError, TypeError, KeyError):
        pass
    text = str(value).strip().lower()
    for name in MEMORY_MODE_NAMES.values():
        if text == name.lower():
            return name
    raise ValueError(
        "'Memory per Thread' must be one of " + ", ".join(MEMORY_MODE_NAMES.values())
        + "; got " + repr(value) + ".")


def read_memory_settings(tiling_options):
    """Read the memory settings from the Tiling Options datasheet.

    Every setting is optional. Left empty, a Scenario behaves the way it did
    before these settings existed: Fixed, at 16 GB per thread, with the limit
    taken from the machine.
    """
    mode = resolve_memory_mode(_cell(tiling_options, "MemoryPerThreadMode"))

    ram_per_thread_gb = _cell(tiling_options, "RamPerThreadGB")
    ram_per_thread_gb = (DEFAULT_RAM_PER_THREAD_GB if ram_per_thread_gb is None
                         else float(ram_per_thread_gb))
    if ram_per_thread_gb <= 0:
        raise ValueError("'RAM per Thread (GB)' must be greater than 0.")

    max_memory_gb = _cell(tiling_options, "MaxMemoryGB")
    if max_memory_gb is not None:
        max_memory_gb = float(max_memory_gb)
        if max_memory_gb <= 0:
            raise ValueError("'Maximum Memory (GB)' must be greater than 0, or left empty.")

    return MemorySettings(mode, ram_per_thread_gb, max_memory_gb)


# ============================================================================
# ESTIMATING
# ============================================================================

def window_cells(nrows, ncols, radius, buffer=0):
    """Cells in one moving window, which can be no larger than the raster itself."""
    side = 2 * (int(radius) + int(buffer or 0)) + 1
    return min(side, int(nrows)) * min(side, int(ncols))


def estimate_omniscape_memory(nrows, ncols, radius, buffer=0, solver="cg+amg",
                              flow_potential=False, normalized_current=False,
                              n_condition_layers=0, four_neighbors_only=False,
                              calibration=1.0):
    """Estimate what one Omniscape.jl run on an nrows x ncols raster needs.

    Returns the memory each thread adds and the memory the run needs once,
    whatever its thread count, both in bytes. See the notes at the top of this
    module for what each part covers. calibration scales the whole estimate,
    so that a run which measured more than was predicted can correct the
    estimate for the tiles after it.
    """
    cells = int(nrows) * int(ncols)
    needs_flow_potential = bool(flow_potential or normalized_current)

    accumulators = 1 + (1 if needs_flow_potential else 0)
    per_thread_full_size = accumulators * cells * BYTES_PER_CELL

    per_node = BYTES_PER_WINDOW_NODE.get(
        str(solver).strip().lower(), max(BYTES_PER_WINDOW_NODE.values()))
    if four_neighbors_only:
        per_node *= FOUR_NEIGHBOUR_WINDOW_SCALE
    per_thread_window = window_cells(nrows, ncols, radius, buffer) * per_node

    shared_rasters = (SHARED_RASTERS_ALWAYS + int(n_condition_layers or 0)
                      + (1 if needs_flow_potential else 0)
                      + (1 if normalized_current else 0))
    shared_rasters_bytes = shared_rasters * cells * BYTES_PER_CELL

    scale = AUTO_SAFETY_FACTOR * max(1.0, float(calibration))
    per_thread = (per_thread_full_size + per_thread_window) * scale
    shared = JULIA_BASE_OVERHEAD_GB * GIB * max(1.0, float(calibration)) + shared_rasters_bytes * scale
    return MemoryEstimate(int(per_thread), int(shared))


def fixed_memory_estimate(ram_per_thread_gb):
    """The Fixed mode estimate: the user's figure per thread, nothing shared.

    'RAM per Thread' has always been read as covering everything a thread
    brings with it, so nothing is added on top.
    """
    return MemoryEstimate(int(float(ram_per_thread_gb) * GIB), 0)


def updated_calibration(current, observed_peak_bytes, predicted_bytes):
    """Raise the calibration when a run measured more than it was predicted to use.

    Only ever raises it. A run that came in under its estimate says little
    about the next tile, which may have more to solve, while one that came in
    over it shows the estimate is too low for these inputs.
    """
    if not observed_peak_bytes or not predicted_bytes:
        return current
    return max(float(current), observed_peak_bytes / float(predicted_bytes))


# ============================================================================
# BUDGETING
# ============================================================================

# Linux enforces memory limits for SLURM jobs (--mem), Docker, Kubernetes and
# systemd services through cgroups, and psutil does not see them: it reports
# the whole machine. A limit above the cgroup's would let the kernel's
# out-of-memory killer stop Julia before the watchdog ever does, so the cgroup
# is read directly. Values at or above this are how cgroups say "no limit".
CGROUP_ROOT = "/sys/fs/cgroup"
PROC_SELF_CGROUP = "/proc/self/cgroup"
_CGROUP_UNLIMITED = 2 ** 60


def _read_int(path):
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return None if value >= _CGROUP_UNLIMITED else value


def _read_stat(path, key):
    try:
        with open(path) as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_ancestors(root, relative):
    """The cgroup directory and every directory above it, up to the mount point.

    A limit can be set on any ancestor - SLURM sets it on the job and runs the
    work in a step below it - and the tightest one is what applies. Inside a
    container the path in /proc/self/cgroup may be the host's, which does not
    exist under the container's mount; the mount point itself still does.
    """
    parts = [p for p in relative.strip("/").split("/") if p]
    paths = ["/".join([root] + parts[:i]) for i in range(len(parts), -1, -1)]
    return [p for p in paths if p == root or os.path.isdir(p)]


def cgroup_memory(root=CGROUP_ROOT, proc_self_cgroup=PROC_SELF_CGROUP):
    """Return (limit, in_use) bytes for the cgroup this process runs in.

    Either is None when there is no cgroup limit or it cannot be read (always,
    on Windows and macOS). in_use leaves out inactive file cache, which the
    kernel reclaims before it kills anything, the same way Docker and
    Kubernetes count it.
    """
    try:
        with open(proc_self_cgroup) as f:
            lines = [line.strip().split(":", 2) for line in f if line.strip()]
    except OSError:
        return None, None

    v2 = next((path for hid, controllers, path in lines if hid == "0" and controllers == ""), None)
    v1 = next((path for hid, controllers, path in lines if "memory" in controllers.split(",")), None)

    if v1 is not None:
        base = root + "/memory"
        dirs = _cgroup_ancestors(base, v1)
        limit_file, usage_file, stat_file, inactive = (
            "memory.limit_in_bytes", "memory.usage_in_bytes", "memory.stat", "total_inactive_file")
    elif v2 is not None:
        dirs = _cgroup_ancestors(root, v2)
        limit_file, usage_file, stat_file, inactive = (
            "memory.max", "memory.current", "memory.stat", "inactive_file")
    else:
        return None, None

    limits = [v for v in (_read_int(d + "/" + limit_file) for d in dirs) if v is not None]
    if not limits:
        return None, None
    limit = min(limits)

    in_use = None
    for d in dirs:                                   # the innermost cgroup that reports usage
        usage = _read_int(d + "/" + usage_file)
        if usage is not None:
            in_use = max(0, usage - _read_stat(d + "/" + stat_file, inactive))
            break
    return limit, in_use


def system_memory():
    """Return (total, available) RAM in bytes, or (None, None) without psutil.

    Where a cgroup limits this process (SLURM, containers), its limit stands in
    for installed RAM and what is left of it for free RAM, whenever those are
    smaller than what the machine reports.
    """
    if psutil is None:
        return None, None
    memory = psutil.virtual_memory()
    total, available = memory.total, memory.available
    limit, in_use = cgroup_memory()
    if limit is not None:
        total = min(total, limit)
        if in_use is not None:
            available = min(available, max(0, limit - in_use))
        available = min(available, total)
    return total, available


def memory_budget(max_memory_gb, total_bytes, available_bytes, concurrent_jobs=1):
    """Work out how much memory the run, and this job within it, may use.

    The run limit is the user's Maximum Memory, never more than
    SAFE_FRACTION_OF_RAM of the machine, and that fraction when the user sets
    none. Jobs that run at the same time split it evenly. A job is also never
    given more than that same fraction of what is free when it starts, so
    other programs - including other runs SyncroSim has going - are counted.

    Returns limits in bytes (None meaning no limit could be worked out) and
    notes worth putting in the run log.
    """
    jobs = max(1, int(concurrent_jobs or 1))
    notes = []
    requested = None if max_memory_gb is None else float(max_memory_gb) * GIB

    if total_bytes is None:
        if requested is None:
            notes.append("System memory could not be read (psutil is not installed), "
                         "so no memory limit is applied.")
            return MemoryBudget(None, None, notes)
        notes.append("System memory could not be read (psutil is not installed), "
                     "so the Maximum Memory setting is used as given.")
        return MemoryBudget(int(requested), int(requested / jobs), notes)

    ceiling = total_bytes * SAFE_FRACTION_OF_RAM
    if requested is None:
        run_limit = ceiling
        notes.append(f"No Maximum Memory set: using {SAFE_FRACTION_OF_RAM:.0%} of "
                     f"installed RAM ({format_gb(ceiling)} of {format_gb(total_bytes)}).")
    elif requested > ceiling:
        run_limit = ceiling
        notes.append(f"Maximum Memory of {format_gb(requested)} is more than "
                     f"{SAFE_FRACTION_OF_RAM:.0%} of installed RAM; limited to {format_gb(ceiling)}.")
    else:
        run_limit = requested

    job_limit = run_limit / jobs
    if jobs > 1:
        notes.append(f"Split between {jobs} jobs running at the same time: "
                     f"{format_gb(job_limit)} each.")

    if available_bytes is not None:
        free_ceiling = available_bytes * SAFE_FRACTION_OF_RAM
        if job_limit > free_ceiling:
            notes.append(f"Only {format_gb(available_bytes)} of RAM is free right now; "
                         f"this job is limited to {format_gb(free_ceiling)}.")
            job_limit = free_ceiling

    return MemoryBudget(int(run_limit), int(job_limit), notes)


def plan_threads(requested_threads, estimate, job_limit_bytes):
    """Choose how many Julia threads fit in this job's memory limit.

    Always at least one: a single-threaded run that might not fit is still
    attempted, because the estimate is deliberately pessimistic and the
    watchdog stops the run if it really does go over.
    """
    requested = max(1, int(requested_threads))
    if job_limit_bytes is None:
        estimated = estimate.shared_bytes + requested * estimate.per_thread_bytes
        return ThreadPlan(requested, estimated, True, False)

    room = job_limit_bytes - estimate.shared_bytes
    if estimate.per_thread_bytes <= 0:
        by_memory = requested
    else:
        by_memory = int(room // estimate.per_thread_bytes) if room > 0 else 0

    threads = max(1, min(requested, by_memory))
    estimated = estimate.shared_bytes + threads * estimate.per_thread_bytes
    return ThreadPlan(threads, int(estimated), estimated <= job_limit_bytes, by_memory < requested)


# ============================================================================
# RUNNING JULIA
# ============================================================================

def parallel_config_lines(threads, batch_size):
    """The [General Options] lines that switch Omniscape.jl's threading on or off."""
    if threads > 1 or batch_size > 1:
        return f"parallelize = true\nparallel_batch_size = {batch_size}\n"
    return "parallelize = false\n"


_PARALLEL_LINES = re.compile(r"^parallelize = [^\n]*\n(?:parallel_batch_size = [^\n]*\n)?", re.MULTILINE)


def rewrite_parallel_config(config_text, threads, batch_size):
    """Replace the threading lines of an existing config.ini, for a retry with fewer threads."""
    rewritten, count = _PARALLEL_LINES.subn(parallel_config_lines(threads, batch_size), config_text, count=1)
    if count != 1:
        raise ValueError("config.ini has no 'parallelize' line to rewrite.")
    return rewritten


def heap_size_hint_arg(job_limit_bytes, julia_version):
    """The --heap-size-hint flag for this job, or None where it does not apply.

    The hint (Julia 1.9+) makes the garbage collector work harder as the heap
    approaches it, so memory that is no longer needed is handed back before
    the watchdog's limit is reached. It is set below the limit because the
    collector does not manage everything a run uses: compiled code, GDAL and
    CHOLMOD all allocate outside it.
    """
    if job_limit_bytes is None or julia_version is None or tuple(julia_version) < (1, 9, 0):
        return None
    return f"--heap-size-hint={max(1, int(job_limit_bytes * HEAP_HINT_FRACTION // MIB))}M"


def build_julia_command(julia_exe, run_file, threads, julia_version, job_limit_bytes):
    """Assemble the Julia command line for one run.

    Julia 1.12+ starts an extra interactive thread with `-t N`, which breaks
    Omniscape.jl's per-thread arrays (Omniscape.jl issue #165); `-t N,0`
    disables it and restores the 1.11 behaviour.
    """
    command = [julia_exe]
    hint = heap_size_hint_arg(job_limit_bytes, julia_version)
    if hint:
        command.append(hint)
    if threads > 1:
        newer = julia_version is not None and tuple(julia_version) >= (1, 12, 0)
        command += ["-t", f"{threads},0" if newer else str(threads)]
    command.append(run_file)
    return command


class MemoryWatchdog:
    """Watch a process tree's memory and stop it if it goes over a limit.

    Polls the resident memory of the process and all of its children every
    WATCHDOG_INTERVAL_SECONDS, records the peak, and kills the whole tree the
    first time the total goes over limit_bytes. Use as a context manager
    around waiting for the process. With limit_bytes of None it only measures.
    """

    def __init__(self, pid, limit_bytes, interval=WATCHDOG_INTERVAL_SECONDS):
        self.pid = pid
        self.limit_bytes = limit_bytes
        self.interval = interval
        self.peak_bytes = 0
        self.exceeded = False
        self.available = psutil is not None
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def start(self):
        if not self.available:
            return
        self._thread = threading.Thread(target=self._run, name="omniscape-memory-watchdog", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _tree(self):
        parent = psutil.Process(self.pid)
        return [parent] + parent.children(recursive=True)

    def _tree_rss(self):
        total = 0
        for process in self._tree():
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    def _kill_tree(self):
        try:
            processes = self._tree()
        except psutil.NoSuchProcess:
            return
        for process in reversed(processes):          # children before the parent
            try:
                process.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def _run(self):
        while not self._stop.is_set():
            try:
                rss = self._tree_rss()
            except psutil.NoSuchProcess:
                return
            self.peak_bytes = max(self.peak_bytes, rss)
            if self.limit_bytes is not None and rss > self.limit_bytes:
                self.exceeded = True
                self._kill_tree()
                return
            self._stop.wait(self.interval)


# ============================================================================
# REPORTING
# ============================================================================

def killed_by_os_for_memory(exit_code, os_name=os.name):
    """Whether an exit code looks like the Linux/macOS out-of-memory killer's SIGKILL.

    Popen reports death by a signal as the negative signal number; a shell or
    wrapper script in between reports it as 128 + the signal number.
    """
    return os_name != "nt" and exit_code in (-9, 137)


def format_gb(n_bytes):
    """Bytes as a short GB figure for the run log."""
    if n_bytes is None:
        return "unknown"
    return f"{n_bytes / GIB:.1f} GB"


def describe_estimate(estimate, mode):
    """One line saying what the estimate is made of."""
    if mode == "Fixed":
        return f"{format_gb(estimate.per_thread_bytes)} per thread (Fixed, from RAM per Thread)"
    return (f"{format_gb(estimate.shared_bytes)} shared + "
            f"{format_gb(estimate.per_thread_bytes)} per thread (Automatic)")
