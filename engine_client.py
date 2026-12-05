"""engine_client — drives a RESIDENT engine_cli.py child.

The UI process NEVER imports torch. The child loads the checkpoint once
and stays up across jobs. STOP/quit kills it (memory pool teardown).
"""
import json
import os
import queue
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.abspath(__file__))
CLI = os.path.join(REPO, "engine_cli.py")
CLI_MOSS = os.path.join(REPO, "engine_cli_moss.py")
CLI_MUSIC = os.path.join(REPO, "engine_cli_music.py")
PYTHON = sys.executable


class EngineClient:
    def __init__(self, device="mps", backend="sa3"):
        self.device = device
        self.backend = backend          # "sa3" (torch/MPS) | "moss" (MLX) | "music" (torch/MPS)
        self._cli = {"sa3": CLI, "moss": CLI_MOSS, "music": CLI_MUSIC}[backend]
        self._jobs = queue.Queue()
        self._worker = None
        self._proc = None
        self._sink = None
        self._lock = threading.Lock()
        self._ready = False
        self._stopping = False
        self._load_timed_out = False
        self._log_f = None
        # a hung load (dead MPS init, stalled network) must not pin the
        # UI on WAIT… forever; override with VRSFX_LOAD_TIMEOUT seconds
        self._load_timeout = float(os.environ.get("VRSFX_LOAD_TIMEOUT", "300"))

    def set_sink(self, sink):
        self._sink = sink

    def _emit(self, ev):
        if self._sink:
            try:
                self._sink(ev)
            except Exception:
                pass

    def start_worker(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._drain, daemon=True)
            self._worker.start()

    def enqueue(self, job):
        self._jobs.put(job)

    def stop(self):
        """Abort queue + kill resident host (next generate respawns)."""
        with self._lock:
            p = self._proc
            self._proc = None
            self._ready = False
            self._stopping = True
            try:
                while True:
                    self._jobs.get_nowait()
            except queue.Empty:
                pass
        if p is not None and p.poll() is None:
            try:
                if p.stdin:
                    p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    p.stdin.flush()
            except Exception:
                pass
            try:
                p.kill()
            except Exception:
                pass
            try:
                if p.stdout:
                    p.stdout.close()
            except Exception:
                pass
        lf, self._log_f = self._log_f, None
        if lf is not None:
            try:
                lf.close()
            except Exception:
                pass

    def _ensure_host(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc
            log = os.path.join(REPO, ".cache", "engine.log")
            os.makedirs(os.path.dirname(log), exist_ok=True)
            # rotate instead of appending forever
            try:
                if os.path.getsize(log) > 5_000_000:
                    os.replace(log, log + ".1")
            except OSError:
                pass
            env = dict(os.environ)
            env["TORCH_ALLOW_F16_REDUCTION"] = "0"
            # Offline hardening (2026-12-04): both engines run 100% local
            # — SA3 conditions from the local snapshot dir (engine_cli
            # rewrites the t5gemma config) and MOSS loads from the oMLX
            # weights dir. Force the hub OFF so a cold load can never
            # phone huggingface.co (probed: offline SA3 load+generate OK,
            # offline MOSS load OK; zero endpoints). Escape hatch:
            # VRSFX_HUB_ONLINE=1 re-enables hub traffic for debugging.
            if os.environ.get("VRSFX_HUB_ONLINE") != "1":
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
            if self._log_f is not None:
                try:
                    self._log_f.close()
                except Exception:
                    pass
            self._log_f = open(log, "ab")
            proc = subprocess.Popen(
                [PYTHON, "-u", self._cli], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._log_f,
                cwd=REPO, env=env, text=True, bufsize=1)
            self._proc = proc
            self._ready = False
            self._stopping = False
            self._load_timed_out = False
        self._emit(("status", 0, None, None, "loading engine (once)…", None))

        # watchdog: kill a load that never answers, so the read loop below
        # hits EOF and the job fails loudly instead of hanging the UI
        timed_out = threading.Event()

        def _watchdog():
            if not timed_out.wait(self._load_timeout):
                self._load_timed_out = True
                try:
                    proc.kill()
                except Exception:
                    pass

        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("event")
                if kind == "state":
                    self._emit(("status", 0, None, None,
                                ev.get("detail") or ev.get("state"), None))
                elif kind == "error":
                    self._emit(("error", 0, None, "engine",
                                ev.get("detail", "engine error"), None))
                    return None
                elif kind == "ready":
                    self._ready = True
                    self._emit(("status", 0, None, None,
                                ev.get("detail") or "engine ready", None))
                    return proc
            # EOF before ready: host died (or the watchdog killed it)
            if self._load_timed_out:
                self._emit(("error", 0, None, "engine",
                            f"engine load timed out after "
                            f"{self._load_timeout:g}s (host killed)", None))
            elif not self._stopping:
                self._emit(("error", 0, None, "engine",
                            "engine host died while loading", None))
            return None
        finally:
            timed_out.set()

    def _drain(self):
        while True:
            job = self._jobs.get()
            try:
                self._run_job(job)
            except Exception as e:
                if self._stopping:
                    continue  # errors after an intentional STOP are noise
                self._emit(("error", job.get("item_id"), None, "harness",
                            f"{type(e).__name__}: {e}", None))

    def _run_job(self, job):
        proc = self._ensure_host()
        if proc is None:
            return  # _ensure_host already reported why (load/timeout/death)
        if proc.poll() is not None:
            self._emit(("error", job.get("item_id"), None, "engine",
                        "engine host died", None))
            return
        n = int(job.get("n", 1))
        seeds = job.get("seeds")
        if not isinstance(seeds, list) or not seeds:
            seeds = [job.get("seed", 42)] * n
        payload = {
            "prompt": job["prompt"],
            "duration": job["dur"],
            "seed": seeds[0],
            "seeds": seeds,
            "steps": job.get("steps", 8),
            "cfg_scale": job.get("cfg_scale", 1.0),
            "n": n,
            "device": self.device,
            "out_dir": job.get("out_dir"),
        }
        item_id = job["item_id"]
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except Exception as e:
            self._emit(("error", item_id, None, "harness",
                        f"write failed: {e}", None))
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._ready = False
            try:
                proc.kill()
            except Exception:
                pass
            return
        finished = False
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("event")
            if kind == "clip":
                self._emit(("clip", item_id, ev.get("path"),
                            ev.get("rms"), ev.get("guarded", False)))
            elif kind == "error":
                self._emit(("error", item_id, None, "engine",
                            ev.get("detail", "engine error"), None))
                return
            elif kind == "state":
                self._emit(("status", item_id, None, None,
                            ev.get("detail") or ev.get("state"), None))
            elif kind == "done":
                self._emit(("status", item_id, None, None, "done", None))
                finished = True
                return
            elif kind == "ready":
                self._ready = True
        # EOF without done: the host died mid-job. Without this the UI
        # would sit on WAIT… forever (busy flag never cleared).
        if not finished and not self._stopping:
            self._emit(("error", item_id, None, "engine",
                        "engine host died mid-job", None))
        with self._lock:
            if self._proc is proc:
                self._proc = None
                self._ready = False
