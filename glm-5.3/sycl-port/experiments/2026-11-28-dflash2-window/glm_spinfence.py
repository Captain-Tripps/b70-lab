"""GLM spin fence (2026-11-28): every system-scope spin on a host word in glm_fast.dp.cpp (the MoE route/answer waits)
gets a system acquire fence before each load. A running B70 kernel's plain or atomic load never sees a later host
write (ds4 flag_test3/4); a fence before each load does. Without it a kernel that starts before the host's answer spins
to its ~60 s clock bound - the pipelined window's stalls (11-28 W3-W8 hang, crew rounds of seconds).
usage: python glm_spinfence.py <glm_fast.dp.cpp>"""
import pathlib, sys
p = pathlib.Path(sys.argv[1]); raw = p.read_bytes(); crlf = b"\r\n" in raw
s = raw.decode("utf-8").replace("\r\n", "\n")
old = ("while (/* SYCL: atomic load, not volatile */ sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed, "
       "sycl::memory_scope::system")
old2 = ("while (((/* SYCL: atomic load, not volatile */ sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed, "
        "sycl::memory_scope::system")
F = "(sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system), 0), "
n1, n2 = s.count(old), s.count(old2)
if (n1, n2) != (5, 1):
    raise SystemExit("anchor counts %d %d" % (n1, n2))
s = s.replace(old, old.replace("sycl::atomic_ref<", "/* (spin fence) */ " + F + "sycl::atomic_ref<", 1))
s = s.replace(old2, old2.replace("sycl::atomic_ref<", "/* (spin fence) */ " + F + "sycl::atomic_ref<", 1))
p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
print("spin fence: %d loops" % (n1 + n2), "crlf" if crlf else "lf")
