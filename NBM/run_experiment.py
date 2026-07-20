# -*- coding: utf-8 -*-
"""
run_experiment.py  –  Launch all 4 processes at once
======================================================
Starts fl_server.py and all three fl_farm_client.py processes as
subprocesses, routing their stdout/stderr to labelled log files and
the terminal simultaneously.

Usage
-----
  cd FL-Wind-NBM/NBM
  python run_experiment.py

  # To force re-train (ignores cached checkpoints):
  python run_experiment.py --reset

Output logs
-----------
  logs/server.log
  logs/client_Penmanshiel.log
  logs/client_Kelmarsh.log
  logs/client_HillOfTowie.log

Stopping
--------
  Ctrl+C  – sends SIGTERM to all child processes and waits for them.
"""

import os
import sys
import time
import argparse
import subprocess
import threading
import signal
from pathlib import Path

# -- config --------------------------------------------------------------------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
LOG_DIR     = os.path.join(SCRIPT_DIR, "logs")
SERVER_BOOT_WAIT = 3      # seconds to wait after starting server before clients

FARMS = ["Penmanshiel", "Kelmarsh", "HillOfTowie"]

# -- helpers -------------------------------------------------------------------

def tee_output(proc_stream, log_file, prefix: str, stop_event: threading.Event):
    """
    Read lines from proc_stream, write to log_file AND stdout with a prefix.
    Stops when stop_event is set or stream closes.
    """
    with open(log_file, "w", buffering=1) as f:
        while not stop_event.is_set():
            line = proc_stream.readline()
            if not line:
                break
            decoded = line.decode("utf-8", errors="replace")
            f.write(decoded)
            f.flush()
            print(f"[{prefix}] {decoded}", end="")


def start_process(cmd, log_path, prefix, stop_event,env=None):
    """Launch a subprocess, start a tee thread, return (proc, thread)."""
    proc = subprocess.Popen(
        cmd,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        cwd    = SCRIPT_DIR,
        env=env
    )
    t = threading.Thread(
        target   = tee_output,
        args     = (proc.stdout, log_path, prefix, stop_event),
        daemon   = True,
    )
    t.start()
    return proc, t


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FL Experiment Launcher")
    parser.add_argument(
        "--reset", action="store_true",
        help="Pass --reset to fl_server to ignore cached checkpoints"
    )
    args = parser.parse_args()

    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    processes   = []
    tee_threads = []
    stop_event  = threading.Event()

    python = sys.executable   # same interpreter as this script

    # -- 1. Start server -------------------------------------------------------
    server_cmd = [python, os.path.join(SCRIPT_DIR, "fl_server.py")]
    if args.reset:
        server_cmd.append("--reset")

    print("[launcher] Starting fl_server.py …")
    srv_proc, srv_tee = start_process(
        server_cmd,
        os.path.join(LOG_DIR, "server.log"),
        "SERVER",
        stop_event,
    )
    processes.append(("server", srv_proc))
    tee_threads.append(srv_tee)

    # Give server time to bind and start listening
    print(f"[launcher] Waiting {SERVER_BOOT_WAIT}s for server to start …")
    time.sleep(SERVER_BOOT_WAIT)

    # -- 2. Start one farm client per farm -------------------------------------
#    for farm in FARMS:
#        client_cmd = [
#            python,
#            os.path.join(SCRIPT_DIR, "fl_farm_client.py"),
#            "--farm", farm,
#        ]
    FARM_GPUS = {"Penmanshiel": "0", "Kelmarsh": "3", "HillOfTowie": "5"}

    for farm in FARMS:
        client_cmd = [
            python,
            os.path.join(SCRIPT_DIR, "fl_farm_client.py"),
            "--farm", farm,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = FARM_GPUS[farm]
        print(f"[launcher] Starting fl_farm_client.py --farm {farm} …")
        proc, tee = start_process(
            client_cmd,
            os.path.join(LOG_DIR, f"client_{farm}.log"),
            farm[:4].upper(),
            stop_event,
            env=env
        )
        processes.append((farm, proc))
        tee_threads.append(tee)
        time.sleep(0.5)   # slight stagger to avoid socket race

    print("\n[launcher] All processes started. Waiting for completion …")
    print("[launcher] Press Ctrl+C to abort.\n")

    # -- 3. Wait for all processes to finish (or Ctrl+C) -----------------------
    def handle_sigterm(signum, frame):
        print("\n[launcher] Caught signal – terminating child processes …")
        stop_event.set()
        for name, proc in processes:
            try:
                proc.terminate()
            except Exception:
                pass

    signal.signal(signal.SIGINT,  handle_sigterm)
    signal.signal(signal.SIGTERM, handle_sigterm)

    exit_codes = {}
    for name, proc in processes:
        code = proc.wait()
        exit_codes[name] = code
        status = "? OK" if code == 0 else f"? exit {code}"
        print(f"[launcher] {name:15s} finished  {status}")

    stop_event.set()
    for t in tee_threads:
        t.join(timeout=2)

    # -- 4. Summary ------------------------------------------------------------
    print("\n[launcher] ---------- Experiment complete ----------")
    for name, code in exit_codes.items():
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"  {name:20s}  {status}")
    print(f"\n[launcher] Logs saved to: {LOG_DIR}/")

    all_ok = all(c == 0 for c in exit_codes.values())
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()