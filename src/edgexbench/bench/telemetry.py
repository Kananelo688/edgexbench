"""
FILENAME:       src/edgexbench/bench/telemetry.py
DESCRIPTION:    Software power and memory telemetry, per platform, where the hardware exposes it.

                Power availability differs sharply across the four platforms and the differences
                are not incidental to the study:

                  Jetson Orin Nano  INA3221 rails under sysfs hwmon. Board-level, includes SoC,
                                    memory and the rest of the module.
                  Raspberry Pi 5    PMIC ADC via vcgencmd, per-rail volts and amps. Covers the
                                    board's own rails, not the USB-C input.
                  x86 host          Intel RAPL energy counters, package domain only.
                  Hailo-8           hailortcli power measurement, where the board and firmware
                                    support it. Device only, not the carrier.
                  Coral Edge TPU    nothing. No telemetry of any kind is exposed.

                Every sampler therefore answers available() before it is used, and an
                unavailable one states WHY. A blank power column must distinguish "this platform
                cannot be measured in software" from "nobody ran the meter", because a reader
                comparing a table of energy figures cannot otherwise tell, and the first is a
                finding while the second is an omission.

                NOTE: software power is NOT a substitute for the external meter. These counters
                have unknown accuracy, unknown update rates and different domains per platform,
                so they are comparable WITHIN a platform (model A against model B) and not
                across platforms. Cross-platform energy claims rest on the external measurement.
AUTHOR:         Kananelo Chabeli
DATE-CREATED:   2026-12-20
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

# Polling interval for the sampling thread. Fast enough to characterise a sub-second inference
# loop, slow enough that the sampler's own CPU cost does not perturb what it measures.
DEFAULT_INTERVAL_S: float = 0.05

HWMON_ROOT = Path("/sys/class/hwmon")
RAPL_ROOT = Path("/sys/class/powercap")
THERMAL_ROOT = Path("/sys/class/thermal")


def _read_int(path: Path) -> int | None:
    """Read a single integer from a sysfs file.

    Args:
        path: File to read.

    Returns:
        The integer, or None when the file is absent or unreadable.

    Raises:
        None.
    """
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_text(path: Path) -> str:
    """Read and strip a sysfs text file.

    Args:
        path: File to read.

    Returns:
        The stripped contents, or an empty string.

    Raises:
        None.
    """
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _summarise(samples: list[tuple[float, float]], prefix: str, source: str) -> dict[str, Any]:
    """Reduce a list of timestamped power samples to ledger columns.

    Energy is integrated by the trapezoidal rule over the actual sample timestamps rather than
    assuming the nominal interval, because a polling thread on a loaded edge device does not keep
    time well and assuming it does would bias the energy figure.

    Args:
        samples: (monotonic seconds, milliwatts) pairs in order.
        prefix: Column name prefix, e.g. "power".
        source: Description of where the numbers came from.

    Returns:
        Ledger columns, always including the source and sample count.

    Raises:
        None.
    """
    if len(samples) < 2:
        return {f"{prefix}_source": source,
                f"{prefix}_samples": len(samples),
                f"{prefix}_note": "too few samples to integrate"}

    values = [mw for _, mw in samples]
    energy_mj = 0.0
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        energy_mj += (p0 + p1) / 2.0 * (t1 - t0)       # mW * s = mJ

    span = samples[-1][0] - samples[0][0]
    return {f"{prefix}_source": source,
            f"{prefix}_samples": len(samples),
            f"{prefix}_mean_mw": round(sum(values) / len(values), 2),
            f"{prefix}_peak_mw": round(max(values), 2),
            f"{prefix}_min_mw": round(min(values), 2),
            f"{prefix}_energy_mj": round(energy_mj, 3),
            f"{prefix}_span_s": round(span, 3)}


class _PollingSampler:
    """Base for samplers that read an instantaneous power figure on a timer.

    Attributes:
        name: Sampler name, recorded in the results.
    """

    name: str = "polling"

    def __init__(self, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        """Prepare the sampler.

        Args:
            interval_s: Seconds between samples.
        """
        self.interval_s = interval_s
        self._samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source = self.name

    def read_mw(self) -> float | None:
        """Read instantaneous power in milliwatts.

        Returns:
            Milliwatts, or None when the reading failed.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError

    def available(self) -> tuple[bool, str]:
        """Report whether this sampler can measure here.

        Returns:
            (True, source description) or (False, reason).

        Raises:
            None.
        """
        return (self.read_mw() is not None, self._source)

    def start(self) -> None:
        """Begin sampling in a background thread.

        Returns:
            None.

        Raises:
            None.
        """
        self._samples = []
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                value = self.read_mw()
                if value is not None:
                    self._samples.append((time.monotonic(), value))
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=loop, name=f"{self.name}-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """Stop sampling and summarise.

        Returns:
            Ledger columns.

        Raises:
            None.
        """
        self._stop.set()
        if self._thread is not None:
            # SAFETY: bounded join. A wedged sampler must not hold up the benchmark; its absence
            # costs a column, its hang would cost the run.
            self._thread.join(timeout=2.0)
            self._thread = None
        return _summarise(self._samples, "power", self._source)


class INA3221Sampler(_PollingSampler):
    """Jetson board power, read from the INA3221 monitor exposed through sysfs hwmon.

    The Orin family exposes several rails; the one that matters for a whole-board figure is
    VDD_IN, the module input. Per-rail values are also summarised so that a GPU-bound model and
    a CPU-bound one can be told apart, which matters here because the preprocessing deliberately
    runs on the host CPU on every platform.

    Attributes:
        name: Sampler name.
    """

    name = "ina3221"

    def __init__(self, interval_s: float = DEFAULT_INTERVAL_S,
                 rail: str = "VDD_IN") -> None:
        """Locate the INA3221 channels.

        Args:
            interval_s: Seconds between samples.
            rail: Preferred rail label for the headline figure. When absent, every channel is
                summed instead, which is the correct fallback on boards that expose the rails
                separately with no combined input channel.
        """
        super().__init__(interval_s)
        self.rail = rail
        self._channels: list[tuple[str, Path, Path]] = []
        self._preferred: tuple[str, Path, Path] | None = None
        self._discover()

    def _discover(self) -> None:
        """Find every INA3221 voltage/current channel pair under hwmon.

        Returns:
            None.

        Raises:
            None.
        """
        if not HWMON_ROOT.exists():
            self._source = "no /sys/class/hwmon on this machine"
            return
        for hwmon in sorted(HWMON_ROOT.glob("hwmon*")):
            if "ina3221" not in _read_text(hwmon / "name").lower():
                continue
            for index in (1, 2, 3):
                volt = hwmon / f"in{index}_input"       # millivolts
                curr = hwmon / f"curr{index}_input"     # milliamps
                if not (volt.exists() and curr.exists()):
                    continue
                label = (_read_text(hwmon / f"in{index}_label")
                         or _read_text(hwmon / f"curr{index}_label")
                         or f"{hwmon.name}:ch{index}")
                self._channels.append((label, volt, curr))
                if label.upper() == self.rail.upper():
                    self._preferred = (label, volt, curr)

        if not self._channels:
            self._source = "no INA3221 channels found under /sys/class/hwmon"
        elif self._preferred is not None:
            self._source = f"ina3221 rail {self._preferred[0]}"
        else:
            labels = ",".join(label for label, _, _ in self._channels)
            self._source = f"ina3221 sum of rails [{labels}]"

    def read_mw(self) -> float | None:
        """Read board power in milliwatts.

        Returns:
            Milliwatts, or None when no channel could be read.

        Raises:
            None.
        """
        channels = [self._preferred] if self._preferred else self._channels
        total = 0.0
        read_any = False
        for _, volt_path, curr_path in channels:          # type: ignore[misc]
            mv, ma = _read_int(volt_path), _read_int(curr_path)
            if mv is None or ma is None:
                continue
            total += (mv * ma) / 1000.0                   # mV * mA = uW; /1000 -> mW
            read_any = True
        return total if read_any else None

    def channel_breakdown(self) -> dict[str, float]:
        """Read every rail at once, for a one-off snapshot rather than a time series.

        Returns:
            Mapping of rail label to milliwatts, empty when nothing could be read.

        Raises:
            None.
        """
        out: dict[str, float] = {}
        for label, volt_path, curr_path in self._channels:
            mv, ma = _read_int(volt_path), _read_int(curr_path)
            if mv is not None and ma is not None:
                out[label] = round((mv * ma) / 1000.0, 2)
        return out


class PiPMICSampler(_PollingSampler):
    """Raspberry Pi 5 board power, read from the PMIC ADC through vcgencmd.

    vcgencmd pmic_read_adc reports each rail twice, once as a voltage and once as a current,
    named <RAIL>_V and <RAIL>_A. Power is the per-rail product summed across rails. This covers
    the board's internal rails and NOT the USB-C input, so it understates wall power and must
    not be compared against the Jetson's module-input figure.

    Attributes:
        name: Sampler name.
    """

    name = "pi-pmic"

    # e.g. "VDD_CORE_A current(7)=6.25000000A" / "EXT5V_V volt(24)=5.07421875V"
    _LINE = re.compile(r"^\s*(?P<rail>\w+?)_(?P<kind>[AV])\s+\w+\(\d+\)=(?P<value>[0-9.]+)[AV]\s*$")

    def __init__(self, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        """Check that vcgencmd is present.

        Args:
            interval_s: Seconds between samples.
        """
        super().__init__(interval_s)
        self._vcgencmd = shutil.which("vcgencmd")
        self._source = ("vcgencmd pmic_read_adc, sum of board rails"
                        if self._vcgencmd else "vcgencmd not found on PATH")

    @classmethod
    def parse(cls, text: str) -> float | None:
        """Parse vcgencmd output into total milliwatts.

        Separated from the subprocess call so the parsing is testable without a Pi.

        Args:
            text: Raw stdout from `vcgencmd pmic_read_adc`.

        Returns:
            Total milliwatts across rails that reported both a voltage and a current, or None
            when no complete rail was found.

        Raises:
            None.
        """
        volts: dict[str, float] = {}
        amps: dict[str, float] = {}
        for line in text.splitlines():
            match = cls._LINE.match(line)
            if not match:
                continue
            value = float(match.group("value"))
            (volts if match.group("kind") == "V" else amps)[match.group("rail")] = value

        paired = set(volts) & set(amps)
        if not paired:
            return None
        return sum(volts[rail] * amps[rail] for rail in paired) * 1000.0

    def read_mw(self) -> float | None:
        """Read board power in milliwatts.

        Returns:
            Milliwatts, or None when vcgencmd is missing or returned nothing usable.

        Raises:
            None.
        """
        if not self._vcgencmd:
            return None
        try:
            done = subprocess.run([self._vcgencmd, "pmic_read_adc"], capture_output=True,
                                  text=True, timeout=2.0, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return self.parse(done.stdout) if done.returncode == 0 else None


class RAPLSampler:
    """x86 package energy, read from the Intel RAPL powercap counters.

    RAPL exposes a monotonically increasing energy counter rather than an instantaneous power,
    so this reads the counter at each end rather than polling. That is strictly better: it cannot
    miss a spike between samples. It covers the CPU package only — not the board, not DRAM unless
    a dram domain is present — so it is not comparable with the Jetson or Pi figures.

    Attributes:
        name: Sampler name.
    """

    name = "rapl"

    def __init__(self) -> None:
        """Locate the package energy counters."""
        self._domains: list[tuple[str, Path]] = []
        for zone in sorted(RAPL_ROOT.glob("intel-rapl:*")):
            counter = zone / "energy_uj"
            if counter.exists():
                self._domains.append((_read_text(zone / "name") or zone.name, counter))
        self._source = (f"intel-rapl domains [{','.join(n for n, _ in self._domains)}]"
                        if self._domains else "no intel-rapl powercap domains present")
        self._start: dict[str, int] = {}
        self._t0 = 0.0

    def available(self) -> tuple[bool, str]:
        """Report whether RAPL counters are readable.

        Returns:
            (True, source description) or (False, reason).

        Raises:
            None.
        """
        if not self._domains:
            return (False, self._source)
        # Readable only as root on many kernels after the Platypus disclosure.
        if any(_read_int(path) is None for _, path in self._domains):
            return (False, "intel-rapl counters present but not readable (try as root)")
        return (True, self._source)

    def start(self) -> None:
        """Record the starting energy counters.

        Returns:
            None.

        Raises:
            None.
        """
        self._t0 = time.monotonic()
        self._start = {name: value for name, path in self._domains
                       if (value := _read_int(path)) is not None}

    def stop(self) -> dict[str, Any]:
        """Read the counters again and report the delta.

        Returns:
            Ledger columns.

        Raises:
            None.
        """
        span = time.monotonic() - self._t0
        total_uj = 0.0
        for name, path in self._domains:
            end = _read_int(path)
            begin = self._start.get(name)
            if end is None or begin is None:
                continue
            # The counter wraps; a negative delta means it did, and the measurement for that
            # window is unusable rather than merely small.
            if end < begin:
                return {"power_source": self._source,
                        "power_note": f"rapl counter for {name} wrapped; window discarded"}
            total_uj += end - begin
        if total_uj <= 0 or span <= 0:
            return {"power_source": self._source, "power_note": "no energy accumulated"}
        return {"power_source": self._source,
                "power_energy_mj": round(total_uj / 1000.0, 3),
                "power_mean_mw": round(total_uj / 1000.0 / span, 2),
                "power_span_s": round(span, 3),
                "power_samples": 2}


class HailoPowerSampler(_PollingSampler):
    """Hailo-8 device power, via hailortcli.

    Support depends on the board: measurement requires an INA on the module and firmware that
    exposes it, and several M.2 and mPCIe carriers do not have one. The availability check runs
    the tool once rather than assuming.

    NOTE: UNVERIFIED on the target hardware. The subcommand and output format of hailortcli vary
    across HailoRT releases; if availability reports false on a board that does have an INA,
    check `hailortcli measure-power --help` against the parser below before concluding the
    hardware lacks the sensor.

    Attributes:
        name: Sampler name.
    """

    name = "hailo"

    _VALUE = re.compile(r"([0-9]*\.?[0-9]+)\s*W", re.IGNORECASE)

    def __init__(self, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        """Check that hailortcli is present.

        Args:
            interval_s: Seconds between samples.
        """
        super().__init__(interval_s)
        self._cli = shutil.which("hailortcli")
        self._source = ("hailortcli measure-power (device only, excludes carrier)"
                        if self._cli else "hailortcli not found on PATH")

    @classmethod
    def parse(cls, text: str) -> float | None:
        """Extract a wattage from hailortcli output.

        Args:
            text: Raw stdout.

        Returns:
            Milliwatts, or None when no wattage was found.

        Raises:
            None.
        """
        match = cls._VALUE.search(text)
        return float(match.group(1)) * 1000.0 if match else None

    def read_mw(self) -> float | None:
        """Read device power in milliwatts.

        Returns:
            Milliwatts, or None when unavailable.

        Raises:
            None.
        """
        if not self._cli:
            return None
        try:
            done = subprocess.run([self._cli, "measure-power"], capture_output=True, text=True,
                                  timeout=5.0, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return self.parse(done.stdout) if done.returncode == 0 else None


class NullSampler:
    """A sampler for platforms with no software power telemetry.

    Exists so that the absence is recorded as a stated fact rather than an empty cell. The Edge
    TPU is the case this was written for: it exposes nothing, and the paper has to say so.

    Attributes:
        name: Sampler name.
    """

    name = "none"

    def __init__(self, reason: str = "this platform exposes no software power telemetry") -> None:
        """Record why no measurement is possible.

        Args:
            reason: Explanation written into the results.
        """
        self.reason = reason

    def available(self) -> tuple[bool, str]:
        """Report unavailability and why.

        Returns:
            (False, reason).

        Raises:
            None.
        """
        return (False, self.reason)

    def start(self) -> None:
        """Do nothing.

        Returns:
            None.
        """
        return None

    def stop(self) -> dict[str, Any]:
        """Report the absence.

        Returns:
            Ledger columns naming the reason.

        Raises:
            None.
        """
        return {"power_source": "unavailable", "power_note": self.reason,
                "power_samples": 0}


def auto_sampler(platform: str, interval_s: float = DEFAULT_INTERVAL_S) -> Any:
    """Choose the best available power sampler for a platform.

    Tried in order of how directly each measures the device under test, and the first that
    reports itself available wins. A platform with nothing available gets a NullSampler carrying
    the reasons that were tried, so the results state what was attempted rather than only that
    nothing was found.

    Args:
        platform: Platform name, matching the export target.
        interval_s: Seconds between samples for the polling samplers.

    Returns:
        A sampler conforming to bench.runner.ResourceSampler.

    Raises:
        None.
    """
    order: list[Any]
    if platform == "jetson":
        order = [INA3221Sampler(interval_s)]
    elif platform == "hailo":
        # The Hailo board sits in a host; the host's own rails are measured too when present,
        # because the accelerator figure alone omits the preprocessing the host is doing.
        order = [HailoPowerSampler(interval_s), INA3221Sampler(interval_s),
                 PiPMICSampler(interval_s), RAPLSampler()]
    elif platform == "tpu":
        order = [INA3221Sampler(interval_s), PiPMICSampler(interval_s), RAPLSampler()]
    else:
        order = [PiPMICSampler(interval_s), INA3221Sampler(interval_s), RAPLSampler()]

    tried: list[str] = []
    for sampler in order:
        usable, reason = sampler.available()
        if usable:
            return sampler
        tried.append(f"{sampler.name}: {reason}")

    extra = " Coral exposes no power telemetry of any kind." if platform == "tpu" else ""
    return NullSampler("no software power source available (" + "; ".join(tried) + ")." + extra)


def read_thermals() -> dict[str, float]:
    """Read every thermal zone, in degrees Celsius.

    Taken before and after a measurement. A device that heats across a sweep throttles, and a
    throttled late model is slower for a reason that has nothing to do with its architecture —
    which would corrupt exactly the ranking this study is built on.

    Returns:
        Mapping of zone type to temperature, empty where no zones are exposed.

    Raises:
        None.
    """
    out: dict[str, float] = {}
    if not THERMAL_ROOT.exists():
        return out
    for zone in sorted(THERMAL_ROOT.glob("thermal_zone*")):
        name = _read_text(zone / "type") or zone.name
        milli = _read_int(zone / "temp")
        if milli is not None:
            out[name] = round(milli / 1000.0, 1)
    return out


def thermal_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    """Summarise how much the device heated during a measurement.

    Args:
        before: Thermals read before the timed loop.
        after: Thermals read after it.

    Returns:
        Ledger columns giving the hottest zone at each end and the largest rise.

    Raises:
        None.
    """
    if not before or not after:
        return {"thermal_note": "no thermal zones exposed"}
    rises = {zone: after[zone] - before[zone] for zone in before if zone in after}
    hottest = max(after, key=lambda z: after[z])
    worst = max(rises, key=lambda z: rises[z]) if rises else ""
    return {"temp_start_c": round(max(before.values()), 1),
            "temp_end_c": round(max(after.values()), 1),
            "temp_hottest_zone": hottest,
            "temp_rise_c": round(rises.get(worst, 0.0), 1),
            "temp_rise_zone": worst}