"""
ensure_built.py -- build the four shared libraries before anything imports the campaign's bindings.

The campaign's bindings (campaign/torso_engine.py, campaign/gbs_engine.py) rebuild a missing or stale library with
the campaign's Makefile, which is written for the Linux server and fails on macOS. Importing this module first
builds all four libraries with neuro/build.sh, which knows both systems, whenever one is missing or older than its
source. Every entry point of the addendum imports it before any campaign module.
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(os.path.dirname(HERE), "campaign", "engine")
PAIRS = [(os.path.join(ENGINE, "libtorso.so"), [os.path.join(ENGINE, "torso_engine.c")]),
         (os.path.join(ENGINE, "libgbs.so"), [os.path.join(ENGINE, "torso_engine.c"),
                                              os.path.join(ENGINE, "gbs_engine.c")]),
         (os.path.join(HERE, "libpar.so"), [os.path.join(ENGINE, "torso_engine.c"),
                                           os.path.join(ENGINE, "gbs_engine.c"),
                                           os.path.join(HERE, "par_engine.c")]),
         (os.path.join(HERE, "libthr.so"), [os.path.join(ENGINE, "torso_engine.c"),
                                           os.path.join(ENGINE, "gbs_engine.c"),
                                           os.path.join(HERE, "par_engine.c"),
                                           os.path.join(HERE, "thr_engine.c")])]


def stale():
    return [lib for lib, srcs in PAIRS
            if not os.path.exists(lib) or os.path.getmtime(lib) < max(os.path.getmtime(s) for s in srcs)]


if stale():
    r = subprocess.run(["bash", os.path.join(HERE, "build.sh")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    if r.returncode != 0 or stale():
        raise SystemExit("neuro/build.sh could not build the libraries:\n" + r.stdout
                         + "\nA C compiler is needed (on macOS: xcode-select --install).")
