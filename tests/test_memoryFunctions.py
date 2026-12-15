"""Unit tests for the memory planning and enforcement in src/memoryFunctions.py.

memoryFunctions has no SyncroSim, GDAL or rasterio dependency, so these run
anywhere with pandas, psutil and pytest.
"""

import os
import subprocess
import sys
import time

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import memoryFunctions as mf  # noqa: E402
from memoryFunctions import GIB  # noqa: E402


def tiling(**columns):
    return pd.DataFrame({name: [value] for name, value in columns.items()})


# --- Reading settings ---------------------------------------------------------

def test_empty_datasheet_keeps_the_old_behaviour():
    settings = mf.read_memory_settings(pd.DataFrame())
    assert settings == mf.MemorySettings("Fixed", 16.0, None)


def test_columns_added_in_2_10_may_be_missing_or_null():
    settings = mf.read_memory_settings(tiling(RamPerThreadGB=8, MaxMemoryGB=float("nan")))
    assert settings == mf.MemorySettings("Fixed", 8.0, None)


@pytest.mark.parametrize("value", [1, "1", "Automatic", "automatic", 1.0])
def test_mode_is_read_from_its_id_or_its_name(value):
    assert mf.read_memory_settings(tiling(MemoryPerThreadMode=value)).mode == "Automatic"


def test_unknown_mode_is_an_error():
    with pytest.raises(ValueError, match="Memory per Thread"):
        mf.read_memory_settings(tiling(MemoryPerThreadMode="Sometimes"))


def test_non_positive_maximum_is_an_error():
    with pytest.raises(ValueError, match="Maximum Memory"):
        mf.read_memory_settings(tiling(MaxMemoryGB=0))


# --- Budget -------------------------------------------------------------------

def test_no_maximum_uses_the_safe_share_of_installed_ram():
    budget = mf.memory_budget(None, 64 * GIB, 64 * GIB, 1)
    assert budget.run_limit_bytes == pytest.approx(64 * GIB * mf.SAFE_FRACTION_OF_RAM, rel=1e-9)
    assert budget.job_limit_bytes == budget.run_limit_bytes


def test_maximum_is_honoured_when_it_fits():
    budget = mf.memory_budget(20, 64 * GIB, 60 * GIB, 1)
    assert budget.run_limit_bytes == 20 * GIB
    assert budget.job_limit_bytes == 20 * GIB


def test_maximum_above_installed_ram_is_clamped():
    budget = mf.memory_budget(128, 64 * GIB, 60 * GIB, 1)
    assert budget.run_limit_bytes == int(64 * GIB * mf.SAFE_FRACTION_OF_RAM)
    assert any("limited to" in note for note in budget.notes)


def test_concurrent_jobs_split_the_run_limit():
    budget = mf.memory_budget(32, 64 * GIB, 60 * GIB, 4)
    assert budget.run_limit_bytes == 32 * GIB
    assert budget.job_limit_bytes == 8 * GIB


def test_a_job_never_gets_more_than_a_safe_share_of_free_memory():
    budget = mf.memory_budget(32, 64 * GIB, 10 * GIB, 1)
    assert budget.job_limit_bytes == int(10 * GIB * mf.SAFE_FRACTION_OF_RAM)
    assert any("free" in note for note in budget.notes)


def test_without_psutil_the_maximum_is_used_as_given():
    assert mf.memory_budget(12, None, None, 2).job_limit_bytes == 6 * GIB


def test_without_psutil_or_a_maximum_there_is_no_limit():
    budget = mf.memory_budget(None, None, None, 1)
    assert budget.job_limit_bytes is None


# --- Thread planning ----------------------------------------------------------

def test_fixed_sixteen_gb_on_a_32_gb_limit_gives_two_threads():
    plan = mf.plan_threads(8, mf.fixed_memory_estimate(16), 32 * GIB)
    assert plan.threads == 2
    assert plan.limited_by_memory and plan.fits


def test_shared_memory_comes_off_the_top():
    estimate = mf.MemoryEstimate(per_thread_bytes=2 * GIB, shared_bytes=5 * GIB)
    assert mf.plan_threads(8, estimate, 12 * GIB).threads == 3


def test_requested_threads_are_never_exceeded():
    plan = mf.plan_threads(2, mf.fixed_memory_estimate(1), 100 * GIB)
    assert plan.threads == 2 and not plan.limited_by_memory


def test_one_thread_is_attempted_even_when_it_does_not_fit():
    plan = mf.plan_threads(4, mf.fixed_memory_estimate(16), 8 * GIB)
    assert plan.threads == 1
    assert not plan.fits


def test_no_limit_grants_every_requested_thread():
    assert mf.plan_threads(6, mf.fixed_memory_estimate(16), None).threads == 6


# --- Automatic estimate -------------------------------------------------------

def test_per_thread_estimate_grows_with_the_raster():
    small = mf.estimate_omniscape_memory(1000, 1000, 50)
    large = mf.estimate_omniscape_memory(10000, 10000, 50)
    assert large.per_thread_bytes > 20 * small.per_thread_bytes


def test_per_thread_estimate_grows_with_the_radius():
    narrow = mf.estimate_omniscape_memory(2000, 2000, 10)
    wide = mf.estimate_omniscape_memory(2000, 2000, 500)
    assert wide.per_thread_bytes > narrow.per_thread_bytes


def test_window_is_never_larger_than_the_raster():
    assert mf.window_cells(100, 80, radius=1000) == 100 * 80


def test_flow_potential_and_normalized_current_each_need_a_second_accumulator():
    base = mf.estimate_omniscape_memory(5000, 5000, 10)
    with_fp = mf.estimate_omniscape_memory(5000, 5000, 10, flow_potential=True)
    with_norm = mf.estimate_omniscape_memory(5000, 5000, 10, normalized_current=True)
    assert with_fp.per_thread_bytes > 1.9 * base.per_thread_bytes
    assert with_norm.per_thread_bytes == with_fp.per_thread_bytes


def test_cholmod_needs_more_per_window_than_cg_amg():
    amg = mf.estimate_omniscape_memory(4000, 4000, 300, solver="cg+amg")
    chol = mf.estimate_omniscape_memory(4000, 4000, 300, solver="cholmod")
    assert chol.per_thread_bytes > amg.per_thread_bytes


def test_unknown_solver_is_estimated_at_the_most_expensive_rate():
    chol = mf.estimate_omniscape_memory(4000, 4000, 300, solver="cholmod")
    other = mf.estimate_omniscape_memory(4000, 4000, 300, solver="something-new")
    assert other == chol


def test_condition_layers_are_shared_not_per_thread():
    base = mf.estimate_omniscape_memory(5000, 5000, 10)
    cond = mf.estimate_omniscape_memory(5000, 5000, 10, n_condition_layers=2)
    assert cond.per_thread_bytes == base.per_thread_bytes
    assert cond.shared_bytes > base.shared_bytes


def test_calibration_scales_the_estimate_up_but_never_down():
    base = mf.estimate_omniscape_memory(5000, 5000, 10)
    up = mf.estimate_omniscape_memory(5000, 5000, 10, calibration=2.0)
    down = mf.estimate_omniscape_memory(5000, 5000, 10, calibration=0.5)
    assert up.per_thread_bytes == pytest.approx(2 * base.per_thread_bytes, rel=1e-6)
    assert down == base


def test_a_typical_large_raster_gets_far_more_than_sixteen_gb_allows():
    # 10,000 x 10,000 cells, radius 100: each thread's full-size accumulator is
    # under 1 GB, so Automatic fits many more threads than Fixed at 16 GB does.
    estimate = mf.estimate_omniscape_memory(10000, 10000, 100)
    budget = 27 * GIB
    assert mf.plan_threads(8, estimate, budget).threads >= 8
    assert mf.plan_threads(8, mf.fixed_memory_estimate(16), budget).threads == 1


def test_updated_calibration_only_rises():
    assert mf.updated_calibration(1.0, 3 * GIB, 2 * GIB) == pytest.approx(1.5)
    assert mf.updated_calibration(1.5, 1 * GIB, 2 * GIB) == 1.5
    assert mf.updated_calibration(1.2, 0, 2 * GIB) == 1.2


# --- Config and command line --------------------------------------------------

CONFIG = (
    "[General Options]\n"
    "solver = cg+amg\n"
    "parallelize = true\n"
    "parallel_batch_size = 1\n"
    "\n"
    "[Resistance Reclassification]\n"
)


def test_retry_rewrites_threading_off_when_down_to_one_thread():
    rewritten = mf.rewrite_parallel_config(CONFIG, 1, 1)
    assert "parallelize = false\n" in rewritten
    assert "parallel_batch_size" not in rewritten
    assert rewritten.startswith("[General Options]\nsolver = cg+amg\n")
    assert rewritten.endswith("\n[Resistance Reclassification]\n")


def test_rewrite_round_trips_back_on():
    off = mf.rewrite_parallel_config(CONFIG, 1, 1)
    assert mf.rewrite_parallel_config(off, 4, 1) == CONFIG


def test_rewrite_refuses_a_config_without_threading_lines():
    with pytest.raises(ValueError):
        mf.rewrite_parallel_config("[General Options]\nsolver = cg+amg\n", 2, 1)


def test_heap_hint_needs_julia_1_9_and_a_limit():
    assert mf.heap_size_hint_arg(10 * GIB, (1, 8, 5)) is None
    assert mf.heap_size_hint_arg(None, (1, 11, 0)) is None
    assert mf.heap_size_hint_arg(10 * GIB, None) is None
    assert mf.heap_size_hint_arg(10 * GIB, (1, 10, 4)) == "--heap-size-hint=8192M"


def test_command_on_julia_1_12_disables_the_interactive_thread():
    cmd = mf.build_julia_command("julia", "run.jl", 4, (1, 12, 1), 10 * GIB)
    assert cmd == ["julia", "--heap-size-hint=8192M", "-t", "4,0", "run.jl"]


def test_command_on_julia_1_11():
    assert mf.build_julia_command("julia", "run.jl", 4, (1, 11, 0), None) == ["julia", "-t", "4", "run.jl"]


def test_single_thread_command_has_no_thread_flag():
    assert mf.build_julia_command("julia", "run.jl", 1, (1, 8, 0), 10 * GIB) == ["julia", "run.jl"]


# --- Watchdog -----------------------------------------------------------------

ALLOCATE = (
    "import time\n"
    "blocks = []\n"
    "for _ in range({mb}):\n"
    "    blocks.append(bytearray(1024 * 1024))\n"
    "time.sleep({hold})\n"
)


def run_watched(mb, hold, limit_bytes):
    process = subprocess.Popen([sys.executable, "-c", ALLOCATE.format(mb=mb, hold=hold)])
    with mf.MemoryWatchdog(process.pid, limit_bytes, interval=0.05) as watchdog:
        exit_code = process.wait(timeout=60)
    return watchdog, exit_code


@pytest.mark.skipif(mf.psutil is None, reason="psutil not installed")
def test_watchdog_stops_a_process_that_goes_over_its_limit():
    start = time.time()
    watchdog, exit_code = run_watched(mb=400, hold=30, limit_bytes=150 * 1024 ** 2)
    assert watchdog.exceeded
    assert exit_code != 0
    assert time.time() - start < 25          # killed, not left to sleep out
    assert watchdog.peak_bytes > 150 * 1024 ** 2


@pytest.mark.skipif(mf.psutil is None, reason="psutil not installed")
def test_watchdog_measures_without_interfering_under_the_limit():
    watchdog, exit_code = run_watched(mb=100, hold=1, limit_bytes=2 * GIB)
    assert not watchdog.exceeded
    assert exit_code == 0
    assert watchdog.peak_bytes > 90 * 1024 ** 2


@pytest.mark.skipif(mf.psutil is None, reason="psutil not installed")
def test_watchdog_with_no_limit_only_measures():
    watchdog, exit_code = run_watched(mb=50, hold=1, limit_bytes=None)
    assert not watchdog.exceeded and exit_code == 0
    assert watchdog.peak_bytes > 0


# --- Linux cgroup limits (SLURM --mem, containers) -----------------------------

def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_cgroup_v2_limit_and_usage_less_inactive_cache(tmp_path):
    root = tmp_path / "cg"
    job = root / "slurm" / "job_1"
    write(job / "memory.max", str(32 * GIB))
    write(job / "step_0" / "memory.max", "max")
    write(job / "step_0" / "memory.current", str(10 * GIB))
    write(job / "step_0" / "memory.stat", f"anon 1\ninactive_file {2 * GIB}\n")
    write(tmp_path / "self", "0::/slurm/job_1/step_0\n")
    limit, in_use = mf.cgroup_memory(str(root), str(tmp_path / "self"))
    assert limit == 32 * GIB                 # set on the job, applies to the step under it
    assert in_use == 8 * GIB


def test_cgroup_v1_takes_the_tightest_ancestor(tmp_path):
    root = tmp_path / "cg"
    write(root / "memory" / "memory.limit_in_bytes", "9223372036854771712")   # unlimited
    write(root / "memory" / "a" / "memory.limit_in_bytes", str(16 * GIB))
    write(root / "memory" / "a" / "b" / "memory.limit_in_bytes", str(24 * GIB))
    write(root / "memory" / "a" / "b" / "memory.usage_in_bytes", str(3 * GIB))
    write(tmp_path / "self", "4:memory:/a/b\n3:cpu,cpuacct:/a/b\n")
    assert mf.cgroup_memory(str(root), str(tmp_path / "self")) == (16 * GIB, 3 * GIB)


def test_cgroup_v1_with_combined_controllers(tmp_path):
    root = tmp_path / "cg"
    write(root / "memory" / "j" / "memory.limit_in_bytes", str(4 * GIB))
    write(tmp_path / "self", "5:memory,hugetlb:/j\n")
    assert mf.cgroup_memory(str(root), str(tmp_path / "self"))[0] == 4 * GIB


def test_container_seeing_the_hosts_path_falls_back_to_the_mount(tmp_path):
    root = tmp_path / "cg"
    write(root / "memory.max", str(8 * GIB))
    write(root / "memory.current", str(1 * GIB))
    write(tmp_path / "self", "0::/docker/abc123\n")      # not visible inside the container
    assert mf.cgroup_memory(str(root), str(tmp_path / "self")) == (8 * GIB, 1 * GIB)


def test_unlimited_cgroup_means_no_limit(tmp_path):
    root = tmp_path / "cg"
    write(root / "user.slice" / "memory.max", "max")
    write(tmp_path / "self", "0::/user.slice\n")
    assert mf.cgroup_memory(str(root), str(tmp_path / "self")) == (None, None)


def test_no_cgroup_file_means_no_limit(tmp_path):
    # Windows and macOS have no /proc/self/cgroup.
    assert mf.cgroup_memory(str(tmp_path), str(tmp_path / "missing")) == (None, None)


def test_system_memory_uses_the_cgroup_when_it_is_smaller(monkeypatch):
    if mf.psutil is None:
        pytest.skip("psutil not installed")
    monkeypatch.setattr(mf, "cgroup_memory", lambda: (2 * GIB, int(0.5 * GIB)))
    total, available = mf.system_memory()
    assert total == 2 * GIB
    assert available <= int(1.5 * GIB)


def test_system_memory_ignores_a_cgroup_larger_than_the_machine(monkeypatch):
    if mf.psutil is None:
        pytest.skip("psutil not installed")
    real_total = mf.psutil.virtual_memory().total
    monkeypatch.setattr(mf, "cgroup_memory", lambda: (real_total * 10, 0))
    assert mf.system_memory()[0] == real_total


@pytest.mark.parametrize("code,os_name,expected", [
    (-9, "posix", True), (137, "posix", True), (1, "posix", False),
    (-15, "posix", False), (-9, "nt", False), (137, "nt", False),
])
def test_out_of_memory_kill_is_recognised_off_windows(code, os_name, expected):
    assert mf.killed_by_os_for_memory(code, os_name) is expected
