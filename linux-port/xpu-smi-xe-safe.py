#!/usr/bin/env python3
"""
Non-intrusive drop-in replacement for `sudo xpu-smi --query-gpu=...` on Intel
Arc Battlemage GPUs running the Linux `xe` driver (for llama-swap / Grafana).

Reads GPU metrics via sysfs, hwmon, and read-only
DRM_IOCTL_XE_DEVICE_QUERY(MEM_REGIONS) without initializing Level Zero or
opening xe OA/EU-stall streams (which otherwise submit kernel RCS0 jobs that
force CCS0 preemption resets under compute load).
"""
import ctypes
import fcntl
import glob
import json
import os
import struct
import sys
import tempfile
import time

IOC_RW = 3 << 30
DRM_IOCTL_XE_DEVICE_QUERY = IOC_RW | (40 << 16) | (ord("d") << 8) | 0x40
DRM_XE_DEVICE_QUERY_MEM_REGIONS = 1

STATE_FILE = f"/tmp/xpu-smi-safe-state-{os.getuid()}.json"


def read_text(path, default=None):
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except OSError:
        return default


def read_vram_mib(render_dev):
    if not render_dev:
        return 0.0, 0.0
    fd = -1
    try:
        fd = os.open(render_dev, os.O_RDWR)
        q = bytearray(struct.pack("QIIQ2Q", 0, DRM_XE_DEVICE_QUERY_MEM_REGIONS, 0, 0, 0, 0))
        fcntl.ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, q)
        _, _, size, _, _, _ = struct.unpack("QIIQ2Q", q)
        if size < 8:
            return 0.0, 0.0
        buf = (ctypes.c_char * size)()
        q = bytearray(struct.pack("QIIQ2Q", 0, DRM_XE_DEVICE_QUERY_MEM_REGIONS, size, ctypes.addressof(buf), 0, 0))
        fcntl.ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, q)
        raw = bytes(buf)
        num_regions, _ = struct.unpack_from("II", raw, 0)
        off = 8
        for _ in range(num_regions):
            if off + 88 > size:
                break
            mcls, _inst, _mps, tot, used, _cv_tot, _cv_used = struct.unpack_from("HHIQQQQ", raw, off)
            if mcls == 1:  # VRAM
                return used / (1024.0 * 1024.0), tot / (1024.0 * 1024.0)
            off += 88
    except OSError:
        pass
    finally:
        if fd >= 0:
            os.close(fd)
    return 0.0, 0.0


def find_xe_cards():
    bdf_to_render = {}
    for r in glob.glob("/sys/class/drm/renderD*"):
        dev = os.path.join(r, "device")
        if os.path.exists(dev):
            bdf_to_render[os.path.basename(os.path.realpath(dev))] = "/dev/dri/" + os.path.basename(r)

    cards = []
    for c in glob.glob("/sys/class/drm/card[0-9]*"):
        base = os.path.basename(c)
        if "-" in base:
            continue
        dev = os.path.join(c, "device")
        uev = read_text(os.path.join(dev, "uevent"), "")
        if "DRIVER=xe" not in uev:
            continue
        bdf = os.path.basename(os.path.realpath(dev))
        hwmons = sorted(glob.glob(os.path.join(dev, "hwmon/hwmon*")))
        hwmon = hwmons[0] if hwmons else None
        vendor = (read_text(os.path.join(dev, "vendor"), "0x8086") or "0x8086").lower().replace("0x", "").zfill(4)
        device_id = (read_text(os.path.join(dev, "device"), "0xe223") or "0xe223").lower().replace("0x", "").zfill(4)
        parts = bdf.split(":")
        bus = parts[1].lower() if len(parts) >= 2 else "00"
        uuid = f"00000000-0000-00{bus}-0000-0000{device_id}{vendor}"
        name = "Intel(R) Arc(TM) Pro B70 Graphics" if device_id == "e223" else f"Intel(R) Graphics ({device_id})"
        cards.append({
            "bdf": bdf,
            "dev": dev,
            "hwmon": hwmon,
            "render": bdf_to_render.get(bdf),
            "uuid": uuid,
            "name": name,
        })
    cards.sort(key=lambda x: x["bdf"])
    return cards


def load_state():
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    try:
        d = os.path.dirname(STATE_FILE) or "/tmp"
        fd, tmp = tempfile.mkstemp(prefix=".xpu-smi-safe-", dir=d)
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
        os.replace(tmp, STATE_FILE)
    except Exception:
        pass


def read_hwmon_by_label(hwmon):
    out = {}
    if not hwmon:
        return out
    for lp in glob.glob(os.path.join(hwmon, "*_label")):
        lbl = read_text(lp)
        ip = lp[:-6] + "_input"
        val = read_text(ip)
        if lbl and val is not None:
            try:
                out[lbl] = int(val)
            except ValueError:
                pass
    return out


def main():
    query_fields = [
        "index", "name", "uuid", "temperature.gpu", "temperature.memory",
        "power.draw", "utilization.gpu", "memory.used", "memory.total", "fan.speed",
    ]
    noheader = False
    for arg in sys.argv[1:]:
        if arg.startswith("--query-gpu="):
            query_fields = [x.strip() for x in arg.split("=", 1)[1].split(",") if x.strip()]
        elif arg.startswith("--format="):
            if "noheader" in arg:
                noheader = True

    cards = find_xe_cards()
    prev = load_state()
    now = time.monotonic()
    prev_t = prev.get("t")
    prev_cards = prev.get("cards", {})
    dt = (now - prev_t) if (prev_t is not None and now > prev_t) else None

    new_cards_state = {}
    rows = []

    for idx, c in enumerate(cards):
        hw = read_hwmon_by_label(c["hwmon"])
        temp_gpu = hw.get("pkg", 0) / 1000.0
        temp_mem = hw.get("vram", 0) / 1000.0
        energy_uj = hw.get("card")
        idle_ms_str = read_text(os.path.join(c["dev"], "tile0/gt0/gtidle/idle_residency_ms"))
        idle_ms = int(idle_ms_str) if idle_ms_str is not None else None

        power_w = 0.0
        util_pct = 0.0
        pc = prev_cards.get(c["bdf"])
        if dt is not None and dt > 0.05 and pc:
            if energy_uj is not None and pc.get("e") is not None and energy_uj >= pc["e"]:
                power_w = (energy_uj - pc["e"]) / (dt * 1e6)
            if idle_ms is not None and pc.get("i") is not None and idle_ms >= pc["i"]:
                d_idle = idle_ms - pc["i"]
                util_pct = max(0.0, min(100.0, (1.0 - (d_idle / (dt * 1000.0))) * 100.0))

        new_cards_state[c["bdf"]] = {"e": energy_uj, "i": idle_ms}
        mem_used, mem_total = read_vram_mib(c["render"])

        vals = {
            "index": str(idx),
            "name": c["name"],
            "uuid": c["uuid"],
            "temperature.gpu": f"{temp_gpu:.2f}",
            "temperature.memory": f"{temp_mem:.2f}",
            "power.draw": f"{power_w:.2f}",
            "utilization.gpu": f"{util_pct:.2f}",
            "memory.used": f"{mem_used:.4f}",
            "memory.total": f"{int(round(mem_total))}",
            "fan.speed": "N/A",
        }
        rows.append(", ".join(vals.get(k, "N/A") for k in query_fields))

    save_state({"t": now, "cards": new_cards_state})

    if not noheader:
        print(", ".join(query_fields))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
