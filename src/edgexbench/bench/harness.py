"""
FILENAME:       src/edgexbench/bench/harness.py

DESCRIPTION:    The measurement loop: warm-up, timed iterations, percentiles, telemetry and the
                per-platform results ledger.

                Two measurements are taken for every model, and they answer different questions:

                  LATENCY     protocol.iterations calls to Runner.predict(), each with the
                              device drained either side. Gives the per-stage breakdown and the
                              percentiles. This is single-inference responsiveness, which is
                              what a UAV following one target cares about.

                  THROUGHPUT  the same count of device calls in a tight loop with ONE
                              synchronisation at the end, preprocessing hoisted out. This is
                              sustained device rate, which per-iteration synchronisation
                              understates on an asynchronous runtime.

                Reporting one and calling it the other is a common error in edge-benchmark
                papers; both are recorded here and named separately.

                The harness refuses to mix protocols. Before a run it compares the requested
                protocol against every protocol already recorded anywhere in the results tree,
                and a mismatch stops the run unless explicitly overridden.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from edgexbench.bench import telemetry
from edgexbench.bench.runner import (PROTOCOL_FILENAME, MeasurementProtocol, Runner,
                                     RunnerError, Timing, check_comparability, format_clashes,
                                     host_description, peak_rss_bytes, reset_peak_rss)

# Name of each platform's results file. One per platform directory; platforms never share.
LEDGER_FILENAME: str = "bench_log.csv"

# Columns that identify a row. A re-run of one model replaces its row rather than appending a
# duplicate, so a ledger cannot accumulate two answers for the same question.
KEY_FIELDS: tuple[str, str] = ("model", "protocol_digest")


class BenchmarkError(RuntimeError):
    """Raised when a measurement cannot be taken under the stated protocol."""


def record_protocol(protocol: MeasurementProtocol, directory: Path,
                    filename: str = PROTOCOL_FILENAME) -> Path:
    """Record a protocol without displacing the directory's established one.

    The canonical protocol of a results directory is the FIRST one established there. A run
    admitted under --allow-protocol-mismatch is by definition divergent, and if it overwrote the
    canonical record then the next conforming run would be flagged against the override — the
    gate would end up enforcing the exception. Divergent protocols are therefore written
    alongside, under a digest-suffixed name that the comparability scan does not look at, so
    nothing is lost and nothing is poisoned.

    Args:
        protocol: The protocol used for this run.
        directory: The platform's results directory.
        filename: Canonical record name for this kind of measurement.

    Returns:
        Path of the record actually written.

    Raises:
        OSError: If the record cannot be written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    canonical = directory / filename
    if canonical.exists():
        try:
            established = MeasurementProtocol.load(canonical)
        except (OSError, ValueError):
            established = None
        if established is not None and established.digest() != protocol.digest():
            divergent = directory / f"{Path(filename).stem}.{protocol.digest()}.json"
            divergent.write_text(
                json.dumps(asdict(protocol) | {"digest": protocol.digest(),
                                               "divergent_from": established.digest()},
                           indent=2),
                encoding="utf-8")
            return divergent

    canonical.write_text(
        json.dumps(asdict(protocol) | {"digest": protocol.digest()}, indent=2),
        encoding="utf-8")
    return canonical


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def summarise_latency(samples: Sequence[float], prefix: str) -> dict[str, float]:
    """Reduce a series of per-iteration times to ledger columns.

    The median leads rather than the mean. Edge devices produce occasional multi-millisecond
    outliers from scheduler preemption and thermal events, and a mean over a few hundred
    iterations is visibly dragged by them while the median is not. The tail is reported
    separately, as p90 and p99, because for a control loop the tail is the part that matters.

    Args:
        samples: Per-iteration times in milliseconds.
        prefix: Column prefix, e.g. "e2e" or "infer".

    Returns:
        Ledger columns. Empty input yields an empty mapping rather than zeros, so a missing
        measurement is not mistaken for a fast one.

    Raises:
        None.
    """
    if not samples:
        return {}
    values = np.asarray(samples, dtype=np.float64)
    return {f"{prefix}_median_ms": round(float(np.median(values)), 4),
            f"{prefix}_mean_ms": round(float(values.mean()), 4),
            f"{prefix}_std_ms": round(float(values.std(ddof=1)) if values.size > 1 else 0.0, 4),
            f"{prefix}_min_ms": round(float(values.min()), 4),
            f"{prefix}_p90_ms": round(float(np.percentile(values, 90)), 4),
            f"{prefix}_p99_ms": round(float(np.percentile(values, 99)), 4),
            f"{prefix}_max_ms": round(float(values.max()), 4)}


# ---------------------------------------------------------------------------------------------
# Protocol gate
# ---------------------------------------------------------------------------------------------


def enforce_protocol(protocol: MeasurementProtocol, results_root: Path,
                     allow_mismatch: bool = False) -> list[str]:
    """Refuse to add measurements that cannot be compared with those already taken.

    A benchmark campaign spans days and four machines. The realistic failure is not a wrong
    formula, it is a flag changed between sessions — 100 iterations on the Pi in the morning,
    150 on the Jetson that evening — producing a table that looks uniform and is not. The check
    is cheap and it runs before any device is touched.

    Args:
        protocol: The protocol about to be used.
        results_root: Root of the results tree.
        allow_mismatch: Proceed despite a clash, recording that the override was used.

    Returns:
        A list of warning lines, empty when the campaign is consistent.

    Raises:
        BenchmarkError: When a clash is found and allow_mismatch is False.
    """
    clashes = check_comparability(protocol, results_root)
    if not clashes:
        return []

    message = format_clashes(clashes)
    if not allow_mismatch:
        raise BenchmarkError(
            message + "\n  Pass --allow-protocol-mismatch to record anyway; the override is "
                      "written into every row it produces.")
    print(f"\n{message}\n  PROCEEDING UNDER --allow-protocol-mismatch\n", flush=True)
    return message.splitlines()


# ---------------------------------------------------------------------------------------------
# Results ledger
# ---------------------------------------------------------------------------------------------


class ResultLedger:
    """One platform's results file.

    Deliberately stdlib csv and not pandas. The Jetson venv layers over dpkg-managed packages
    where a pandas import is a live numpy ABI hazard, and a sweep that writes its first row
    through a broken import loses every measurement taken before it. The ledger is a flat table
    of scalars and needs nothing more.

    Attributes:
        path: Location of the CSV.
    """

    def __init__(self, path: Path) -> None:
        """Open, or prepare to create, a results file.

        Args:
            path: Location of the CSV.
        """
        self.path = path
        self._rows: list[dict[str, Any]] = []
        self._fieldnames: list[str] = []
        if path.exists():
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self._fieldnames = list(reader.fieldnames or [])
                self._rows = list(reader)

    def upsert(self, row: dict[str, Any]) -> None:
        """Insert a row, replacing any existing row with the same key.

        Args:
            row: The measurement row.

        Returns:
            None.

        Raises:
            None.
        """
        key = tuple(str(row.get(name, "")) for name in KEY_FIELDS)
        for index, existing in enumerate(self._rows):
            if tuple(str(existing.get(name, "")) for name in KEY_FIELDS) == key:
                self._rows[index] = {**existing, **{k: str(v) for k, v in row.items()}}
                break
        else:
            self._rows.append({k: str(v) for k, v in row.items()})
        for name in row:
            if name not in self._fieldnames:
                self._fieldnames.append(name)

    def flush(self) -> Path:
        """Write the ledger atomically.

        Returns:
            The path written.

        Raises:
            OSError: If the file cannot be written.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # SAFETY: keep one pristine copy, and swap atomically so an interrupted write cannot
        # leave a truncated ledger where a complete one used to be.
        backup = self.path.with_suffix(self.path.suffix + ".bak")
        if self.path.exists() and not backup.exists():
            backup.write_bytes(self.path.read_bytes())

        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(temporary, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            writer.writeheader()
            for row in self._rows:
                writer.writerow({name: row.get(name, "") for name in self._fieldnames})
        os.replace(temporary, self.path)
        return self.path


# ---------------------------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------------------------


@dataclass
class ModelResult:
    """Everything measured for one model on one platform.

    Attributes:
        model: Model name.
        row: Flat ledger row.
        timings: Per-iteration stage timings, kept so a distribution can be plotted later.
    """

    model: str
    row: dict[str, Any]
    timings: list[Timing]


def _batches(pool: np.ndarray, batch_size: int, count: int) -> Iterable[np.ndarray]:
    """Yield `count` batches, cycling through the image pool.

    Cycling rather than reusing one image keeps the memory system behaving as it would in
    service. Repeating a single image would let the whole working set sit in cache and report a
    latency no deployment ever sees.

    Args:
        pool: uint8 NHWC array of candidate images.
        batch_size: Images per batch.
        count: Number of batches to yield.

    Returns:
        An iterator of uint8 NHWC batches.

    Raises:
        BenchmarkError: If the pool holds fewer images than one batch.
    """
    if pool.shape[0] < batch_size:
        raise BenchmarkError(f"image pool holds {pool.shape[0]} images, batch size is "
                             f"{batch_size}")
    total = pool.shape[0]
    position = 0
    for _ in range(count):
        if position + batch_size > total:
            position = 0
        yield pool[position:position + batch_size]
        position += batch_size


def measure_latency(runner: Runner, pool: np.ndarray,
                    protocol: MeasurementProtocol) -> list[Timing]:
    """Run the warm-up and the timed iterations.

    Args:
        runner: A loaded runner.
        pool: uint8 NHWC image pool to cycle through.
        protocol: The measurement protocol.

    Returns:
        One Timing per timed iteration.

    Raises:
        BenchmarkError: Propagated from the batcher.
        RunnerError: Propagated from the runner.
    """
    for batch in _batches(pool, protocol.batch_size, protocol.warmup):
        runner.predict(batch)

    timings: list[Timing] = []
    for batch in _batches(pool, protocol.batch_size, protocol.iterations):
        _, timing = runner.predict(batch)
        timings.append(timing)
    return timings


def measure_throughput(runner: Runner, pool: np.ndarray,
                       protocol: MeasurementProtocol) -> dict[str, Any]:
    """Measure sustained device rate with a single synchronisation at the end.

    Preprocessing is hoisted out of the loop and the device is drained once, at the end, so this
    reports how fast the accelerator can be fed rather than how long one round trip takes. On an
    asynchronous runtime the two differ substantially, and quoting the latency reciprocal as
    throughput understates the device.

    NOTE: this is device-only. It excludes the host preprocessing that every platform here is
    required to perform, so it is an upper bound on deployable throughput, not a prediction of
    it. The end-to-end figure beside it is the deployable one.

    Args:
        runner: A loaded runner.
        pool: uint8 NHWC image pool.
        protocol: The measurement protocol.

    Returns:
        Ledger columns for the sustained measurement.

    Raises:
        RunnerError: Propagated from the runner.
    """
    prepared = runner.preprocess(pool[0:protocol.batch_size])

    for _ in range(min(protocol.warmup, 10)):
        runner.infer(prepared)
    runner.sync()

    start = time.perf_counter_ns()
    for _ in range(protocol.iterations):
        runner.infer(prepared)
    runner.sync()
    elapsed_s = (time.perf_counter_ns() - start) / 1e9

    inferences = protocol.iterations * protocol.batch_size
    return {"throughput_ips": round(inferences / elapsed_s, 3) if elapsed_s > 0 else "",
            "throughput_span_s": round(elapsed_s, 4),
            "throughput_mode": "device-only, single sync, preprocessing hoisted"}


def benchmark_model(runner: Runner, model: str, pool: np.ndarray,
                    protocol: MeasurementProtocol, sampler: Any,
                    extra: dict[str, Any] | None = None) -> ModelResult:
    """Measure one model on one platform, end to end.

    Order matters. The peak-RSS mark is reset after loading and after warm-up, so the memory
    figure covers inference and not the load; thermals are read either side of the timed loop so
    a throttling device is visible; and the power sampler runs across the timed loop only.

    Args:
        runner: A runner that has already been loaded.
        model: Model name for the ledger.
        pool: uint8 NHWC image pool to cycle through.
        protocol: The measurement protocol.
        sampler: A ResourceSampler for this platform.
        extra: Additional columns, e.g. export-ledger fields carried forward.

    Returns:
        The completed result.

    Raises:
        BenchmarkError: If the pool is unusable.
        RunnerError: Propagated from the runner.
    """
    row: dict[str, Any] = {"model": model,
                           "platform": runner.platform,
                           "protocol_digest": protocol.digest(),
                           "warmup": protocol.warmup,
                           "iterations": protocol.iterations,
                           "batch_size": protocol.batch_size}
    row.update(runner.info.as_row())
    row.update(extra or {})

    power_usable, power_reason = sampler.available()
    row["power_available"] = power_usable
    if not power_usable:
        row["power_source"] = "unavailable"
        row["power_note"] = power_reason

    # Warm-up first, then clear the high-water mark: otherwise the figure reported for inference
    # is dominated by the peak reached while loading weights and the validation pool.
    for batch in _batches(pool, protocol.batch_size, protocol.warmup):
        runner.predict(batch)
    row["rss_reset"] = reset_peak_rss()
    rss_before = peak_rss_bytes()

    thermals_before = telemetry.read_thermals()
    if power_usable:
        sampler.start()

    timings = [runner.predict(batch)[1]
               for batch in _batches(pool, protocol.batch_size, protocol.iterations)]

    if power_usable:
        row.update(sampler.stop())
    thermals_after = telemetry.read_thermals()

    rss_after = peak_rss_bytes()
    row["rss_peak_bytes"] = rss_after if rss_after is not None else ""
    row["rss_peak_mb"] = round(rss_after / (1 << 20), 2) if rss_after is not None else ""
    row["rss_before_bytes"] = rss_before if rss_before is not None else ""

    row.update(telemetry.thermal_delta(thermals_before, thermals_after))

    for prefix, values in (("e2e", [t.e2e_ms for t in timings]),
                           ("infer", [t.infer_ms for t in timings]),
                           ("pre", [t.pre_ms for t in timings]),
                           ("post", [t.post_ms for t in timings]),
                           ("sync", [t.sync_ms for t in timings])):
        row.update(summarise_latency(values, prefix))

    # Energy per inference is the figure that compares models; total energy only compares runs.
    energy_mj = row.get("power_energy_mj")
    if isinstance(energy_mj, (int, float)) and protocol.iterations:
        row["energy_per_inference_mj"] = round(energy_mj / protocol.iterations, 4)

    row.update(measure_throughput(runner, pool, protocol))
    if row.get("e2e_median_ms"):
        row["e2e_throughput_ips"] = round(1000.0 / float(row["e2e_median_ms"]), 3)

    return ModelResult(model=model, row=row, timings=timings)


def run_sweep(runners: dict[str, Runner], pool: np.ndarray, protocol: MeasurementProtocol,
              out_dir: Path, platform: str, sampler: Any | None = None,
              extra: dict[str, dict[str, Any]] | None = None,
              on_model: Callable[[str, dict[str, Any]], None] | None = None) -> Path:
    """Measure every model for one platform and write that platform's ledger.

    Each model is written as soon as it finishes rather than at the end. A sweep across sixteen
    models on an edge device takes long enough that an interruption is likely, and the work
    already done must survive it.

    Args:
        runners: Mapping of model name to an unloaded runner.
        pool: uint8 NHWC image pool.
        protocol: The measurement protocol.
        out_dir: This platform's results directory.
        platform: Platform name.
        sampler: Power sampler; chosen automatically when None.
        extra: Per-model additional columns, keyed by model name.
        on_model: Called with (model, row) after each model completes.

    Returns:
        Path of the written ledger.

    Raises:
        OSError: If the ledger cannot be written.
    """
    sampler = sampler or telemetry.auto_sampler(platform)
    usable, reason = sampler.available()
    print(f"  power    : {sampler.name} — {reason}" if usable
          else f"  power    : unavailable — {reason}", flush=True)

    record_protocol(protocol, out_dir)
    ledger = ResultLedger(out_dir / LEDGER_FILENAME)
    host = host_description()

    for index, (model, runner) in enumerate(sorted(runners.items()), start=1):
        print(f"\n  [{index}/{len(runners)}] {model}", flush=True)
        try:
            with runner:
                print(f"      device: {runner.info.device}  backend: {runner.info.backend}",
                      flush=True)
                result = benchmark_model(runner, model, pool, protocol, sampler,
                                         extra=(extra or {}).get(model))
            row = {**result.row, **host}
        except (RunnerError, BenchmarkError) as exc:
            # One model that cannot be measured must not end the sweep; the failure is a row.
            print(f"      FAILED: {type(exc).__name__}: {exc}", flush=True)
            row = {"model": model, "platform": platform,
                   "protocol_digest": protocol.digest(),
                   "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300], **host}
        else:
            row["status"] = "ok"
            print(f"      e2e median {row.get('e2e_median_ms')} ms   "
                  f"infer median {row.get('infer_median_ms')} ms   "
                  f"throughput {row.get('throughput_ips')} ips", flush=True)

        ledger.upsert(row)
        ledger.flush()
        if on_model is not None:
            on_model(model, row)

    return ledger.flush()