"""Where the online pipeline gets its samples: a recording being acquired, or one replayed.

A source exposes one probe's AP and LF bands through a small interface the pipeline polls:

- ``layout`` (:class:`~ephysatlas.realtime.probe.ProbeLayout`: the probe, the shank localized and
  the channels used), ``has_lf`` (the probe records an LF band; Neuropixels 2.0 does not, and
  its LF is derived from the wideband AP stream);
- ``fs_ap``, ``fs_lf``, ``n_channels`` (channels used, sync excluded), ``geometry`` (ibldsp, of
  the channels used), ``s2v_ap``, ``s2v_lf`` (``[n_channels]`` volts per int16 count; ``s2v_lf``
  None without an LF band);
- ``start()`` / ``stop()``;
- ``acquired_s()``: seconds of data acquired so far (on the AP clock);
- ``read(band, first_sample, n_samples)``: ``[n_samples, n_channels]`` int16 of a band, the
  channels used in ``layout.channels`` order.

:class:`FileReplaySource` replays SpikeGLX files (e.g. the test recordings of
:mod:`ephysatlas.realtime.data`) as if they were being acquired, at real-time speed, faster, or
with everything available at once (``speed=None``). :class:`SpikeGLXSource` reads a probe that a
running SpikeGLX is acquiring (or playing back as a simulated probe), through SpikeGLX's remote
command server and the SpikeGLX-CPP-SDK.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# Where the SpikeGLX-CPP-SDK's Python wrapper lives (the folder holding ``sglx_pkg``, with
# ``SglxApi.dll`` copied into ``sglx_pkg``); override with the SGLX_SDK_DIR environment variable.
DEFAULT_SGLX_SDK_DIR = (
    Path.home() / "SpikeGLX" / "SpikeGLX-CPP-SDK-main" / "Windows" / "Python"
)


class FileReplaySource:
    """A SpikeGLX recording replayed as an acquisition.

    Args:
        ap_file: The ``.ap.bin`` file (with its ``.meta``); the ``.lf.bin`` next to it is used
            unless ``lf_file`` is given, and without one (Neuropixels 2.0) the LF band is derived
            from the AP band.
        lf_file: The ``.lf.bin`` file.
        speed: Acquisition speed relative to real time (1: real time); None makes the whole
            recording available at ``start()`` (for runs that should not wait).
        shank: The shank to localize (default: the one with the most channels).
    """

    def __init__(
        self,
        ap_file,
        lf_file=None,
        speed: Optional[float] = 1.0,
        shank: Optional[int] = None,
    ):
        import spikeglx

        from .probe import LF_DECIMATION, ProbeLayout

        ap_file = Path(ap_file)
        lf_file = (
            Path(lf_file)
            if lf_file is not None
            else Path(str(ap_file).replace(".ap.", ".lf."))
        )
        self.sr_ap = spikeglx.Reader(ap_file, ignore_warnings=True)
        self.has_lf = lf_file.exists() and lf_file != ap_file
        self.sr_lf = (
            spikeglx.Reader(lf_file, ignore_warnings=True) if self.has_lf else None
        )
        self.name = ap_file.name.split("_g")[0]
        self.fs_ap = float(self.sr_ap.fs)
        self.fs_lf = (
            float(self.sr_lf.fs) if self.has_lf else self.fs_ap / LF_DECIMATION
        )
        n_stream = int(self.sr_ap.nc - self.sr_ap.nsync)
        self.layout = ProbeLayout.from_meta(
            self.sr_ap.meta,
            n_stream,
            has_lf=self.has_lf,
            shank=shank,
            np1_geometry=lambda: self.sr_ap.geometry,
        )
        self.channels = self.layout.channels
        self.n_channels = self.layout.n_channels
        self.geometry = self.layout.geometry
        self.s2v_ap = np.asarray(self.sr_ap.channel_conversion_sample2v["ap"])[
            self.channels
        ]
        self.s2v_lf = (
            np.asarray(self.sr_lf.channel_conversion_sample2v["lf"])[self.channels]
            if self.has_lf
            else None
        )
        self.duration_s = float(
            self.sr_ap.ns / self.fs_ap
            if not self.has_lf
            else min(self.sr_ap.ns / self.fs_ap, self.sr_lf.ns / self.fs_lf)
        )
        self.speed = speed
        self._t0 = None

    @classmethod
    def from_recording_dir(
        cls, rec_dir, speed: Optional[float] = 1.0, shank: Optional[int] = None
    ) -> "FileReplaySource":
        """The SpikeGLX files of a test recording directory (``<dir>/sglx/*.ap.bin``)."""
        ap = sorted(Path(rec_dir).joinpath("sglx").glob("*.ap.bin"))
        if len(ap) != 1:
            raise FileNotFoundError(
                f"expected one .ap.bin in {Path(rec_dir) / 'sglx'}, found {len(ap)}"
            )
        return cls(ap[0], speed=speed, shank=shank)

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def stop(self) -> None:
        self._t0 = None

    def acquired_s(self) -> float:
        if self._t0 is None:
            return 0.0
        if self.speed is None:
            return self.duration_s
        return float(
            min(self.duration_s, (time.perf_counter() - self._t0) * self.speed)
        )

    def read(self, band: str, first_sample: int, n_samples: int) -> np.ndarray:
        if band != "ap" and not self.has_lf:
            raise ValueError("this recording has no LF band (derive it from the AP band)")
        sr = self.sr_ap if band == "ap" else self.sr_lf
        fs = self.fs_ap if band == "ap" else self.fs_lf
        stop = int(first_sample) + int(n_samples)
        if stop > int(round(self.acquired_s() * fs)) + 1:
            raise ValueError(f"{band} samples up to {stop} are not acquired yet")
        if self.layout.identity:
            return np.array(
                sr._raw[int(first_sample) : stop, : self.n_channels], dtype=np.int16
            )
        return np.array(
            sr._raw[int(first_sample) : stop][:, self.channels], dtype=np.int16
        )


def load_sglx(sdk_dir=None):
    """Import the SpikeGLX-CPP-SDK Python wrapper (``sglx_pkg.sglx``) from ``sdk_dir``."""
    sdk = Path(sdk_dir or os.environ.get("SGLX_SDK_DIR") or DEFAULT_SGLX_SDK_DIR)
    dll_dir = sdk / "sglx_pkg"
    if not (dll_dir / "SglxApi.dll").exists():
        raise FileNotFoundError(
            f"SglxApi.dll not found in {dll_dir}: download the SpikeGLX-CPP-SDK and copy "
            "Windows/API/SglxApi.dll into Windows/Python/sglx_pkg (or set SGLX_SDK_DIR)"
        )
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(dll_dir))
    if str(sdk) not in sys.path:
        sys.path.insert(0, str(sdk))
    from sglx_pkg import sglx

    return sglx


class SpikeGLXSource:
    """An imec probe acquired by a running SpikeGLX, read through its remote command server.

    SpikeGLX streams an imec probe as one stream of 16-bit words per sample: the AP channels,
    then for a probe with an LF band (Neuropixels 1.0) the LF channels (upsampled to the AP rate
    in memory), then the sync word(s). AP samples are fetched as they are; LF samples are the LF
    channels at every 12th sample. A probe without an LF band (Neuropixels 2.0: one wideband
    signal) has ``has_lf`` False and its LF is derived from the AP samples. Only the channels of
    the shank localized are fetched (:attr:`layout`, from SpikeGLX's site map). The acquisition
    clock is the stream's sample count since :meth:`start`. Enable the command server in
    SpikeGLX (Options / Command Server Settings) and start a run before :meth:`start`.

    Args:
        probe: Logical imec probe index (``ip``).
        address, port: The SpikeGLX command server.
        sdk_dir: Folder holding the SDK's ``sglx_pkg`` (see :func:`load_sglx`).
        lf_downsample: AP samples per LF sample (12 for Neuropixels 1.0; the decimation of a
            derived LF band).
        shank: The shank to localize (default: the one with the most channels).
    """

    JS_IMEC = 2

    def __init__(
        self,
        probe: int = 0,
        address: str = "localhost",
        port: int = 4142,
        sdk_dir=None,
        lf_downsample: int = 12,
        shank: Optional[int] = None,
    ):
        from ctypes import byref, c_double, c_int

        from .probe import ProbeLayout

        self._sglx = s = load_sglx(sdk_dir)
        self.ip, self.lf_downsample = int(probe), int(lf_downsample)
        self.h = s.c_sglx_createHandle()
        if not s.c_sglx_connect(self.h, address.encode(), int(port)):
            raise ConnectionError(
                f"cannot connect to SpikeGLX at {address}:{port} ({self._error()}). Is SpikeGLX "
                "running, with Options / Command Server Settings enabled on this port? If that "
                "dialog shows a network address rather than 127.0.0.1, pass it with --sglx ADDRESS."
            )
        nval = c_int()
        if not s.c_sglx_getStreamAcqChans(byref(nval), self.h, self.JS_IMEC, self.ip):
            raise RuntimeError(
                f"cannot read the channels of imec probe {self.ip}: {self._error()}"
            )
        counts = [int(s.c_sglx_getint(self.h, i)) for i in range(nval.value)]
        n_ap, n_lf = (counts + [0, 0])[:2]
        if n_ap == 0:
            raise ValueError(f"imec probe {self.ip} streams no AP channel")
        self.n_ap, self.has_lf = int(n_ap), int(n_lf) > 0
        if self.has_lf and n_lf != n_ap:
            raise ValueError(
                f"imec probe {self.ip} streams {n_ap} AP but {n_lf} LF channels"
            )
        self.fs_ap = float(s.c_sglx_getStreamSampleRate(self.h, self.JS_IMEC, self.ip))
        self.fs_lf = self.fs_ap / self.lf_downsample
        kv = self._geom_map()
        self.layout = ProbeLayout.from_geom_map(
            kv,
            self.n_ap,
            has_lf=self.has_lf,
            shank=shank,
            np1_geometry=lambda: self._np1_geometry(kv),
        )
        self.channels = self.layout.channels
        self.n_channels = self.layout.n_channels
        mult = c_double()

        def i16_to_volts(chan: int) -> float:
            if not s.c_sglx_getStreamI16ToVolts(
                byref(mult), self.h, self.JS_IMEC, self.ip, int(chan)
            ):
                raise RuntimeError(
                    f"cannot read the gain of channel {chan}: {self._error()}"
                )
            return mult.value

        self.s2v_ap = np.array([i16_to_volts(c) for c in self.channels])
        self.s2v_lf = (
            np.array([i16_to_volts(self.n_ap + c) for c in self.channels])
            if self.has_lf
            else None
        )
        self.geometry = self.layout.geometry
        self.name = f"spikeglx_imec{self.ip}"
        self.speed = 1.0  # live: data arrive in real time
        self.duration_s = np.inf
        self._count0 = None

    def _error(self) -> str:
        err = self._sglx.c_sglx_getError(self.h)
        return err.decode(errors="replace") if isinstance(err, bytes) else str(err)

    def _geom_map(self) -> dict:
        """SpikeGLX's site map of the probe (``getGeomMap``), empty if unavailable."""
        from ctypes import byref, c_int

        kv, nval, length = {}, c_int(), c_int()
        if self._sglx.c_sglx_getGeomMap(byref(nval), self.h, self.ip):
            for i in range(nval.value):
                item = self._sglx.c_sglx_getstr(byref(length), self.h, i)
                item = item.decode() if isinstance(item, bytes) else str(item)
                key, _, val = item.partition("=")
                kv[key.strip()] = val.strip()
        return kv

    def _np1_geometry(self, kv: dict) -> dict:
        """ibldsp geometry of a Neuropixels 1.0 probe, with SpikeGLX's site positions when
        available (``getGeomMap``: x from the shank's left edge, z from the tip row)."""
        import neuropixel

        geometry = {
            k: np.asarray(v) for k, v in neuropixel.trace_header(version=1).items()
        }
        geometry = {k: v[: self.n_ap] for k, v in geometry.items()}
        try:
            x = np.array([float(kv[f"ch{c}_x"]) for c in range(self.n_ap)])
            z = np.array([float(kv[f"ch{c}_z"]) for c in range(self.n_ap)])
            # ibldsp convention: y from the tip site (20 µm for NP1), x as in the meta.
            geometry["x"], geometry["y"] = x, z - z.min() + geometry["y"].min()
        except (KeyError, ValueError):
            pass
        return geometry

    def start(self) -> None:
        count = int(
            self._sglx.c_sglx_getStreamSampleCount(self.h, self.JS_IMEC, self.ip)
        )
        if count == 0:
            raise RuntimeError("SpikeGLX is not running (start a run first)")
        self._count0 = count

    def stop(self) -> None:
        pass  # the SpikeGLX run is the experimenter's

    def _string(self, call, *args) -> str:
        from ctypes import byref, c_char_p

        out = c_char_p()
        try:
            ok = call(byref(out), self.h, *args)
        except Exception:  # an SDK without the call
            return ""
        return out.value.decode(errors="replace") if ok and out.value else ""

    def data_dir(self) -> str:
        """SpikeGLX's main data folder ('' if it cannot be read)."""
        return self._string(self._sglx.c_sglx_getDataDir, 0)

    def run_name(self) -> str:
        """The current run's name ('' if it cannot be read)."""
        return self._string(self._sglx.c_sglx_getRunName)

    def serial_number(self) -> str:
        """The probe's serial number ('' if it cannot be read)."""
        from ctypes import byref, c_char_p, c_int

        slot, sn = c_int(), c_char_p()
        try:
            ok = self._sglx.c_sglx_getStreamSN(
                byref(slot), byref(sn), self.h, self.JS_IMEC, self.ip
            )
        except Exception:
            return ""
        return sn.value.decode(errors="replace") if ok and sn.value else ""

    def close(self) -> None:
        self._sglx.c_sglx_close(self.h)
        self._sglx.c_sglx_destroyHandle(self.h)

    def acquired_s(self) -> float:
        if self._count0 is None:
            return 0.0
        count = int(
            self._sglx.c_sglx_getStreamSampleCount(self.h, self.JS_IMEC, self.ip)
        )
        return max(0.0, (count - self._count0) / self.fs_ap)

    def read(self, band: str, first_sample: int, n_samples: int) -> np.ndarray:
        """``[n_samples, n_channels]`` int16 of a band (the channels used), ``first_sample``
        counted from :meth:`start`.

        SpikeGLX receives one LF sample per 12-sample packet and interpolates it linearly into
        the AP-rate stream, starting from the previous LF sample: LF sample ``m`` is exact at
        stream sample ``12 (m + 1)``. LF is therefore fetched at full rate and taken at those
        samples (SpikeGLX's own ``downsample`` does not land on them).
        """
        if band == "ap":
            return self._fetch(
                self.channels, self._count0 + int(first_sample), int(n_samples)
            )
        if not self.has_lf:
            raise ValueError("this probe has no LF band (derive it from the AP band)")
        k = self.lf_downsample
        chans = self.n_ap + self.channels
        m = self._count0 // k + int(first_sample)  # LF sample index on SpikeGLX's clock
        full = self._fetch(chans, (m + 1) * k, int(n_samples) * k)
        return np.ascontiguousarray(full[::k])

    def _fetch(self, chans: np.ndarray, start: int, n_samples: int) -> np.ndarray:
        """``n_samples`` stream samples of ``chans`` from absolute sample ``start``."""
        from ctypes import POINTER, byref, c_int, c_short

        step = 1
        subset = (c_int * len(chans))(*chans.tolist())
        out, got = np.empty((int(n_samples), len(chans)), dtype=np.int16), 0
        data, ndata = POINTER(c_short)(), c_int()
        while got < n_samples:
            head = self._sglx.c_sglx_fetch(
                byref(data),
                byref(ndata),
                self.h,
                self.JS_IMEC,
                self.ip,
                start,
                int(n_samples - got),
                subset,
                len(chans),
                step,
            )
            if head == 0:
                raise RuntimeError(f"SpikeGLX fetch failed: {self._error()}")
            if head != start:
                raise RuntimeError(
                    f"SpikeGLX returned samples from {head}, not {start}: the requested data have "
                    "left SpikeGLX's buffer (the pipeline fell behind)"
                )
            nt = ndata.value // len(chans)
            if nt == 0:
                time.sleep(0.01)
                continue
            block = np.ctypeslib.as_array(data, shape=(nt * len(chans),)).reshape(
                nt, len(chans)
            )
            take = min(nt, int(n_samples) - got)
            out[got : got + take] = block[:take]
            got += take
            start = head + take * step
        return out
