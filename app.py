"""VerboseSFX V1 — prompt-to-SFX generator (engine on, one click).

THE LOOP: type a prompt → Enter (or GENERATE) → engine_cli.py child
process renders → playable waveform rows appear, one per variant.

Shape (kept deliberately thin):
  app.py           this file — layout + the generate/play/stop verbs
  engine_client.py spawns the one-shot engine child (never imports torch)
  engine_cli.py    the ONLY module that touches torch/stable_audio_3;
                   runs as a subprocess, one per job, killed on Stop/quit
  audio_utils.py   rms + wav save/read
  history_store.py SQLite history (history.db)

The engine host NEVER lives in the UI process (P2 / VQA frozen-clock
lesson: nothing that waits on the model may block a UI thread) and two
renders never share it (one child = one job, then it dies).

Waveform drawing (Flet 1.1.4 facts, verified against the installed lib):
  - a page-level Stack gets NO layout size (unbounded → empty on
    desktop); fixed-size Container/Column/Row DO, so the three-column
    layout is one fixed-size Row and never a Stack;
  - the envelope is one Path of per-bucket VERTICAL Line shapes
    (Path/PathElement shapes are serialized to CanvasKit; flet 1.1.4
    has no path-command enum — a Line shape per bucket is honest and
    simple);
  - no hotkey consumes a key while a text field holds focus (ring mode
    = no typing focus, R10/§7.1).

Run:  .venv/bin/flet run app.py     (or: .venv/bin/python app.py)
"""
import os
import shutil
import subprocess
import sys
import threading
import time

import flet as ft

import audio_utils
import config
import engine_client
import history_store

WIDTH, HEIGHT = 1280, 800
DESIGN_W, DESIGN_H = 1280.0, 800.0
BG, PANEL, BORDER, TXT, MUT = "#0E0E10", "#141416", "#4A4538", "#E8E4DC", "#7A7568"
ACCENT = "#C6A43C"
MONO = "Menlo"

FIELD_BORDER = {
    ft.ControlState.DEFAULT: ft.OutlineInputBorder(
        side=ft.BorderSide(1, BORDER), border_radius=8),
    ft.ControlState.FOCUSED: ft.OutlineInputBorder(
        side=ft.BorderSide(1, ACCENT), border_radius=8),
}

def envelope_bars(envelope, n=72, height=40):
    """Meter as a Row of Containers — Canvas greys out FLET_APP_WEB."""
    ch = []
    if envelope:
        ch = envelope[0]
        if ch and isinstance(ch[0], (list, tuple)) and len(ch[0]) != 2:
            ch = ch[0] if ch else []
    bars = []
    if not ch:
        bars = [ft.Container(width=3, height=4, bgcolor=BORDER, border_radius=1)
                for _ in range(n)]
    else:
        step = max(1, len(ch) // n)
        for i in range(0, min(len(ch), n * step), step):
            pair = ch[i]
            try:
                mag = (abs(float(pair[0])) + abs(float(pair[1]))) / 2.0
            except (TypeError, IndexError, ValueError):
                mag = 0.0
            h = max(3, int(mag * height))
            bars.append(ft.Container(
                width=3, height=h, bgcolor=ACCENT, border_radius=1))
        bars = bars[:n]
    return ft.Container(
        content=ft.Row(bars, spacing=1,
                       vertical_alignment=ft.CrossAxisAlignment.END),
        height=height + 10, padding=6, bgcolor="#1A1814",
        border=ft.Border.all(1, BORDER), border_radius=6)


LENGTHS = ["0.5s", "1s", "2s", "3s", "5s", "7s", "10s", "15s", "30s"]
VARIANTS = [str(i) for i in range(1, config.BATCH_CAP + 1)]
SEED_MODES = ["A · one-seed", "B · per-variant (ladder)"]


class ClipRow:
    """One generated clip: play/stop transport + waveform + file name."""

    def __init__(self, app, path, rms, guarded=False):
        self.app = app
        self.path = path
        self.rms = rms
        self.guarded = guarded
        self.playing = False
        self.proc = None
        self.play_lock = threading.Lock()

        # full waveform, sampled ONCE at load (display only; the saved
        # file is never touched): envelope per channel, two rows if
        # stereo (IDEA.md §7.3: CH-Top / CH-Bot, never mixed to mono)
        data, dur = None, 5.0
        envelope = []
        try:
            chans, dur = audio_utils.read_wav_channels(path)
            envelope = audio_utils.waveform_points(chans, buckets=220)
            data = chans
        except Exception:
            try:
                data, dur = audio_utils.read_wav_mono(path)
                envelope = audio_utils.waveform_points(data, buckets=220)
            except Exception:
                pass
        self.dur = dur
        mono = bool(envelope) and len(envelope) == 1
        s = float(getattr(app, "_scale", 1.0) or 1.0)

        self.icon = ft.Icon(ft.Icons.PLAY_ARROW, size=18 * s, color="#0E0E10")
        pk = 0.0
        try:
            pk = audio_utils.peak(data if data is not None else 0)
        except Exception:
            pass
        self.time_lbl = ft.Text(
            f"{self.dur:.1f}s  rms {self.rms:.3f}  pk {pk:.2f}",
            size=9 * s, color=MUT, font_family=MONO)

        wave_panel = envelope_bars(envelope, height=int(40 * s))

        self.play_btn = ft.FilledButton(
            content="PLAY",
            icon=ft.Icons.PLAY_ARROW,
            width=110 * s, height=40 * s,
            bgcolor=ACCENT, color="#0E0E10",
            on_click=lambda e: self.toggle(),
            tooltip="Play this clip through the Mac speakers (afplay)")

        self.row = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row(
                        controls=[
                            self.play_btn,
                            ft.Column(
                                controls=[
                                    ft.Text(os.path.basename(path)
                                            + ("  silent/copy — NOT saved"
                                               if guarded else ""),
                                            size=11 * s,
                                            color=MUT if guarded else TXT,
                                            font_family=MONO),
                                    ft.Row([self.time_lbl,
                                            ft.Text("mono" if mono else "stereo",
                                                    size=9 * s, color=MUT,
                                                    font_family=MONO)],
                                           spacing=8),
                                ],
                                spacing=2, expand=True),
                        ],
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER),
                    wave_panel,
                ],
                spacing=8),
            bgcolor=PANEL, padding=12,
            border=ft.Border.all(1, BORDER), border_radius=8)

    def _set_playing(self, on):
        self.playing = on
        try:
            self.play_btn.content = "STOP" if on else "PLAY"
            self.play_btn.icon = ft.Icons.STOP if on else ft.Icons.PLAY_ARROW
            self.play_btn.update()
        except Exception:
            pass

    def toggle(self, event=None):
        with self.play_lock:
            p = self.proc
            if p is not None and p.poll() is None:
                p.kill()
                self.proc = None
                self._set_playing(False)
                return
            for r in self.app.rows:
                if r is not self:
                    r.stop()
            wav = self.path
            if not wav or not os.path.isfile(wav):
                self.app.toast("no wav on disk")
                return
            cmd = ["/usr/bin/afplay", wav] if os.path.exists("/usr/bin/afplay") \
                else ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", wav]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                             stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
            except Exception as e:
                self.app.toast(f"play failed: {e}")
                return
            self._set_playing(True)
            self.app.toast(f"playing {os.path.basename(wav)}")
            threading.Thread(target=self._await_done, daemon=True).start()

    def _await_done(self):
        p = None
        with self.play_lock:
            p = self.proc
        if p is not None:
            p.wait()
        with self.play_lock:
            if self.proc is p:
                self.proc = None
                self._set_playing(False)

    def stop(self):
        with self.play_lock:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
            self.proc = None
            self._set_playing(False)


class App:
    def __init__(self, page):
        # NO window geometry/paint tweaks here. Every fixed-size window
        # attempt (1280x800, 1520x840, centered, opaque) produced a dead
        # grey window in every renderer AND every desktop client; the
        # default OS-window path is the only proven-good one. The band
        # scrolls instead of being clipped, and the window stays freely
        # resizable.
        self.page = page
        config.ensure_dirs()
        self.hist = history_store.open_db(config.DB_PATH)
        self._db_lock = threading.Lock()   # UI thread + page threads share it
        self._hist_rows = []
        self.rows = []
        self._job = None
        self._busy = False
        self._exporting = False
        self._scale = 1.0

        self.engine = engine_client.EngineClient(
            device=os.environ.get("VRSFX_DEVICE", "mps"))
        self.engine.set_sink(self.on_engine_event)
        self.engine.start_worker()

        # ---------- prompt (the ONE typing layer, R6) ----------
        self.prompt = ft.TextField(
            value="metallic clang, reverb tail",
            hint_text="type a prompt, press Enter",
            text_size=13, text_style=ft.TextStyle(font_family=MONO, size=13),
            hint_style=ft.TextStyle(size=11, color=MUT),
            filled=True, bgcolor=PANEL,
            border=FIELD_BORDER,
            on_focus=lambda e: self.release_ring(),
            on_blur=lambda e: self.reclaim_ring(),
            on_submit=lambda e: self.generate())
        self.gen_btn = ft.FilledButton(
            content="GENERATE", width=120, height=44,
            bgcolor=ACCENT, color="#0E0E10",
            on_click=lambda e: self.generate())
        self.stop_btn = ft.FilledTonalButton(
            content="STOP", width=90, height=44,
            on_click=lambda e: self.stop_all())

        # ---------- knobs (the engine's REAL params only, §5) ----------
        def knob(name, value, items, width=74):
            dd = ft.Dropdown(
                value=value, options=[ft.dropdown.Option(i) for i in items],
                width=width, text_size=11,
                text_style=ft.TextStyle(font_family=MONO, size=11),
                border=FIELD_BORDER)
            row = ft.Row([
                ft.Text(name, size=9, color=MUT, font_family=MONO), dd],
                spacing=4,
                vertical_alignment=ft.CrossAxisAlignment.CENTER)
            return row, dd

        # knob defaults come from config so the constants are the single
        # source of truth; fall back honestly if a value left LENGTHS
        len_default = f"{config.DURATION:g}s"
        if len_default not in LENGTHS:
            len_default = "5s"
        steps_default = str(config.STEPS)
        steps_opts = [steps_default] + [s for s in ("8", "16", "32")
                                        if s != steps_default]
        cfg_default = f"{config.CFG_SCALE:.1f}"
        cfg_opts = [cfg_default] + [c for c in ("1.0", "3.0", "7.0")
                                    if c != cfg_default]

        self.len_row, self.len_dd = knob("LEN", len_default, LENGTHS, 88)
        self.steps_row, self.steps_dd = knob("STEPS", steps_default,
                                             steps_opts, 64)
        self.var_row, self.var_dd = knob("N", "1", VARIANTS, 56)
        self.cfg_row, self.cfg_dd = knob("CFG", cfg_default, cfg_opts, 72)
        self.mode_row, self.mode_dd = knob("SEED-MODE", SEED_MODES[0], SEED_MODES, 190)
        self.seed_str = ft.TextField(
            value="impact", width=110, text_size=11,
            text_style=ft.TextStyle(font_family=MONO, size=11),
            border=FIELD_BORDER,
            on_focus=lambda e: self.release_ring(),
            on_blur=lambda e: self.reclaim_ring(),
            tooltip="seed key — same key + seed string replays the same "
                    "rolls (bit-exact on cpu; on mps the roll is "
                    "engine-computed but not bitwise-guaranteed)")

        self.export_btn = ft.FilledTonalButton(
            content="EXPORT", width=90, height=44,
            on_click=lambda e: self.export_clips(),
            tooltip="WAV 44.1 + 48k + mp3/m4a into .projects/export, then Finder")
        self.reveal_btn = ft.FilledTonalButton(
            content="FINDER", width=90, height=44,
            on_click=lambda e: self.reveal_export(),
            tooltip="Reveal last export folder in Finder")
        knob_row = ft.Row(
            controls=[self.len_row, self.steps_row, self.var_row, self.cfg_row,
                      self.seed_str, self.mode_row],
            spacing=10, vertical_alignment=ft.CrossAxisAlignment.CENTER,
            wrap=True)

        self.status = ft.Text("engine: warming up…", size=10, color=MUT,
                              font_family=MONO)

        # ---------- results (center) ----------
        self.lane_list = ft.Column(
            controls=[self.empty_lane()],
            spacing=10, scroll=ft.ScrollMode.AUTO, expand=True)

        # ---------- history (right dock, §7.3) ----------
        self.hist_list = ft.Column(spacing=3, expand=True,
                                   scroll=ft.ScrollMode.AUTO)
        self.reload_history()

        # expand=True columns — a 1484px fixed band overflows a default
        # macOS window and Flet 1.1.4 paints a blank grey surface.
        self.left = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row([
                        ft.Text("INPUT", size=10, weight=ft.FontWeight.BOLD,
                                color=TXT, font_family=MONO),
                        ft.Text("(this machine)", size=9, color=MUT,
                                font_family=MONO)], spacing=8),
                    self.prompt,
                    ft.Row([self.gen_btn, self.stop_btn, self.export_btn,
                            self.reveal_btn], spacing=8),
                    ft.Divider(color=BORDER, height=1),
                    ft.Text("KNOBS", size=10, weight=ft.FontWeight.BOLD,
                            color=TXT, font_family=MONO),
                    knob_row,
                    ft.Divider(color=BORDER, height=1),
                    self.status,
                ],
                spacing=12, expand=True, scroll=ft.ScrollMode.AUTO),
            expand=2, bgcolor=PANEL, padding=16,
            border=ft.Border(right=ft.BorderSide(1, BORDER)))

        self.mid = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text("WORKBENCH", size=13,
                            weight=ft.FontWeight.BOLD, color=TXT,
                            font_family=MONO),
                    self.lane_list,
                ],
                spacing=8, expand=True),
            expand=3, padding=16, bgcolor=PANEL,
            border=ft.Border(
                left=ft.BorderSide(1, BORDER),
                right=ft.BorderSide(1, BORDER)))

        self.right = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row([
                        ft.Text("CONTEXT", size=11, weight=ft.FontWeight.BOLD,
                                color=TXT, font_family=MONO),
                        ft.Container(expand=True),
                        ft.IconButton(ft.Icons.REFRESH, icon_size=14,
                                      icon_color=MUT,
                                      on_click=lambda e:
                                      self.reload_history(),
                                      tooltip="reload history")],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Divider(color=BORDER, height=1),
                    ft.Text("HISTORY — click PLAY to audition", size=9, color=MUT,
                            font_family=MONO),
                    self.hist_list,
                ],
                spacing=6, expand=True),
            expand=2, padding=14, bgcolor=PANEL,
            border=ft.Border(left=ft.BorderSide(1, BORDER)))

        band = ft.Row(controls=[self.left, self.mid, self.right],
                      expand=True, spacing=0,
                      alignment=ft.MainAxisAlignment.START,
                      vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        self.page.padding = 0
        self.page.add(band)
        self.band = band
        self.page.on_resize = self.apply_scale
        self.page.on_keyboard_event = self.on_key
        self.page.on_disconnect = self.shutdown
        self.ring_on = True
        self.apply_scale()
        try:
            self.page.update()
        except Exception:
            pass

    # ---------- helpers ----------
    def empty_lane(self):
        return ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text("WORKBENCH LANE", size=11 * self._scale, color=TXT,
                            weight=ft.FontWeight.BOLD, font_family=MONO),
                    ft.Text("No clips yet. GENERATE puts a PLAY card here.",
                            size=11 * self._scale, color=MUT, font_family=MONO),
                ],
                spacing=6),
            padding=16, bgcolor="#1A1814",
            border=ft.Border.all(1, BORDER), border_radius=8)

    def apply_scale(self, e=None):
        w = getattr(self.page, "width", None) or DESIGN_W
        h = getattr(self.page, "height", None) or DESIGN_H
        s = max(0.85, min(1.9, min(float(w) / DESIGN_W, float(h) / DESIGN_H)))
        s = round(s, 2)
        if abs(s - self._scale) < 0.02 and e is not None:
            return
        self._scale = s
        try:
            self.prompt.text_size = 13 * s
            self.prompt.text_style = ft.TextStyle(font_family=MONO, size=13 * s)
            self.prompt.hint_style = ft.TextStyle(size=11 * s, color=MUT)
            self.seed_str.text_size = 11 * s
            self.seed_str.text_style = ft.TextStyle(font_family=MONO, size=11 * s)
            self.status.size = 10 * s
            for btn, bw in ((self.gen_btn, 120), (self.stop_btn, 90),
                            (self.export_btn, 90), (self.reveal_btn, 90)):
                btn.height = 44 * s
                btn.width = bw * s
            for dd, bw in ((self.len_dd, 88), (self.steps_dd, 64),
                           (self.var_dd, 56), (self.cfg_dd, 72),
                           (self.mode_dd, 190)):
                dd.text_size = 11 * s
                dd.text_style = ft.TextStyle(font_family=MONO, size=11 * s)
                dd.width = bw * s
            if self.rows:
                self.refresh()
            else:
                self.lane_list.controls = [self.empty_lane()]
            self.render_history()
            self.page.update()
        except Exception:
            pass

    def refresh(self):
        cards = [r.row for r in self.rows[:4]] or [self.empty_lane()]
        self.lane_list.controls = cards
        try:
            self.lane_list.update()
        except Exception:
            try:
                self.page.update()
            except Exception:
                pass

    def reload_history(self):
        """DB read (lock-guarded) + render. Resize only re-renders the
        cached rows — no DB hit per resize tick."""
        with self._db_lock:
            self._hist_rows = history_store.recent(self.hist, limit=20)
        self.render_history()

    def render_history(self):
        items = []
        for r in self._hist_rows:
            prompt = (r[1] or "")[:48]
            path = r[3]
            rms = float(r[4]) if r[4] is not None else 0.0
            ok = bool(r[5])
            s = self._scale
            play = ft.FilledTonalButton(
                content="PLAY", width=64 * s, height=28 * s,
                disabled=not (path and os.path.isfile(path)),
                on_click=lambda e, p=path, t=prompt, m=rms:
                self.from_history(t, p, m, play=True))
            label = ft.Text(("✗ " if not ok else "") + prompt, size=10 * s,
                            color=MUT if not ok else TXT, font_family=MONO,
                            expand=True)
            items.append(ft.Row([play, label], spacing=6,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER))
        self.hist_list.controls = items or [
            ft.Text("(empty)", size=10, color=MUT, font_family=MONO)]
        try:
            self.hist_list.update()
        except Exception:
            pass

    # ---------- generate ----------
    def read_settings(self):
        dur = float((self.len_dd.value or f"{config.DURATION:g}s").rstrip("s"))
        steps = int(self.steps_dd.value or str(config.STEPS))
        n = int(self.var_dd.value or "1")
        cfg = float(self.cfg_dd.value or f"{config.CFG_SCALE:.1f}")
        mode = "mode-b" if (self.mode_dd.value or "").startswith("B") else "mode-a"
        seed_str = (self.seed_str.value or "impact").strip() or "impact"
        seeds = config.seed_for(seed_str, config.ENGINE_NAME, mode, n)
        return dur, steps, n, mode, seeds, cfg

    def set_busy(self, on, msg=None):
        self._busy = on
        try:
            self.gen_btn.disabled = on
            self.gen_btn.content = "WAIT…" if on else "GENERATE"
            self.gen_btn.update()
        except Exception:
            pass
        if msg:
            self.toast(msg)

    def generate(self, event=None):
        prompt = (self.prompt.value or "").strip()
        if not prompt:
            self.toast("type a prompt first")
            return
        if self._busy:
            self.toast("already generating — STOP to abort")
            return
        dur, steps, n, mode, seeds, cfg = self.read_settings()
        self._job = {"prompt": prompt, "dur": dur, "steps": steps,
                     "n": n, "seeds": seeds, "mode": mode, "cfg": cfg}
        self.rows = []
        self.page.run_thread(self.refresh)
        self.set_busy(True, f"queued · {prompt[:44]}")
        self.engine.enqueue({
            "item_id": 1,
            "prompt": prompt,
            "dur": dur,
            "steps": steps,
            "n": n,
            "seed": seeds[0],
            "seeds": seeds,
            "cfg_scale": cfg,
            "out_dir": config.CACHE_DIR,
        })

    def stop_all(self, event=None):
        self.engine.stop()
        for r in self.rows:
            r.stop()
        self.set_busy(False, "stopped — engine will reload on next generate")

    # ---------- engine events (worker thread → UI, never blocking) ----
    def on_engine_event(self, ev):
        try:
            if ev[0] == "clip":
                path, rms = ev[2], ev[3]
                guarded = bool(ev[4]) if len(ev) > 4 else False
                if path and os.path.exists(path):
                    # card build (wav decode + controls) moves OFF the
                    # drain thread so engine events are never delayed
                    self.page.run_thread(self._add_clip, path, rms, guarded)
            elif ev[0] == "status":
                msg = ev[4] if len(ev) > 4 and ev[4] else str(ev)
                self.toast(msg)
                if msg == "done":
                    self.set_busy(False)
                    self.page.run_thread(self._autoplay)
            elif ev[0] == "error":
                self.set_busy(False)
                self.toast(f"error: {ev[4] if len(ev) > 4 else ev}")
        except Exception:
            import traceback
            traceback.print_exc()

    def _add_clip(self, path, rms, guarded):
        """Runs on a page thread: card build never blocks engine events."""
        self.rows.append(ClipRow(self, path, rms, guarded))
        if not guarded:
            self.hist_row(path, rms)
        self.refresh()

    def _autoplay(self):
        for r in self.rows:
            if not r.guarded:
                r.toggle()
                break

    def hist_row(self, path, rms):
        try:
            lib = os.path.join(config.PROJECTS_DIR, "library")
            os.makedirs(lib, exist_ok=True)
            durable = os.path.join(lib, os.path.basename(path))
            if os.path.abspath(path) != os.path.abspath(durable):
                shutil.copy2(path, durable)
            else:
                durable = path
            job = self._job or {}
            seeds = job.get("seeds") or [None]
            with self._db_lock:
                history_store.add_clip(
                    self.hist, (job.get("prompt") or "")[:80],
                    {"seed": seeds[0], "engine": config.ENGINE_NAME,
                     "mode": job.get("mode", config.MODE_DEFAULT),
                     "steps": job.get("steps"), "cfg": job.get("cfg")},
                    seeds[0],
                    job.get("dur") or 5.0,
                    durable, rms)
            self.page.run_thread(self.reload_history)
        except Exception:
            pass

    # ---------- keyboard (R10/§7.1 state machine) ----------
    def release_ring(self):
        self.ring_on = False            # typing state: keys go to field

    def reclaim_ring(self):
        self.ring_on = True

    def on_key(self, e):
        if e.key == "F2":
            self.stop_all()
            return
        if getattr(e, "meta", False) or getattr(e, "ctrl", False):
            keymap = {"1": 0, "2": 1, "3": 2, "4": 3,
                      "Digit1": 0, "Digit2": 1, "Digit3": 2, "Digit4": 3}
            idx = keymap.get(e.key)
            if idx is not None and idx < len(self.rows):
                self.rows[idx].toggle()
                return
        if not self.ring_on:
            return
        if e.key in (" ", "Space"):
            if self.rows:
                self.rows[0].toggle()

    def toast(self, msg):
        print(f"[sfx] {msg}")
        try:
            self.status.value = msg
            self.status.update()
        except Exception:
            pass

    def from_history(self, prompt, path, rms=0.0, play=False):
        if prompt:
            self.prompt.value = prompt
            try:
                self.prompt.update()
            except Exception:
                pass
        if path and os.path.isfile(path):
            self.rows = [ClipRow(self, path, rms)]
            self.page.run_thread(self.refresh)
            if play:
                self.page.run_thread(lambda: self.rows[0].toggle())

    def export_clips(self, event=None):
        if self._exporting:
            self.toast("export already running")
            return
        self._exporting = True
        try:
            self.export_btn.disabled = True
            self.export_btn.update()
        except Exception:
            pass
        # afconvert/ffmpeg are subprocesses: keep them OFF the UI thread
        self.page.run_thread(self._export_worker)

    def _export_worker(self):
        dest = os.path.join(config.PROJECTS_DIR, "export")
        os.makedirs(dest, exist_ok=True)
        n = 0
        misses = []
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ffmpeg = shutil.which("ffmpeg")
        afconvert = "/usr/bin/afconvert" if os.path.exists("/usr/bin/afconvert") else None
        try:
            for i, r in enumerate(self.rows):
                if r.guarded or not os.path.isfile(r.path):
                    continue
                base = f"SFX_{stamp}_{i + 1:02d}"
                wav44 = os.path.join(dest, base + ".wav")
                shutil.copy2(r.path, wav44)
                n += 1
                wav48 = os.path.join(dest, base + "_48k.wav")
                try:
                    if afconvert:
                        subprocess.check_call(
                            [afconvert, "-f", "WAVE", "-d", "LEI16@48000",
                             r.path, wav48],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        audio_utils.resample_to(r.path, wav48, 48000)
                except Exception as e:
                    misses.append(f"{base}:48k {type(e).__name__}")
                m4a = os.path.join(dest, base + ".m4a")
                mp3 = os.path.join(dest, base + ".mp3")
                try:
                    if afconvert:
                        subprocess.check_call(
                            [afconvert, "-f", "m4af", "-d", "aac", r.path, m4a],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception as e:
                    misses.append(f"{base}:m4a {type(e).__name__}")
                try:
                    if ffmpeg:
                        subprocess.check_call(
                            [ffmpeg, "-y", "-i", r.path, "-q:a", "2", mp3],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception as e:
                    misses.append(f"{base}:mp3 {type(e).__name__}")
        finally:
            self._exporting = False
            try:
                self.export_btn.disabled = False
                self.export_btn.update()
            except Exception:
                pass
        self._last_export = dest
        if n:
            msg = f"exported {n} clip(s) → {dest}"
            if misses:
                msg += f" · {len(misses)} miss(es): " + ", ".join(misses[:4])
            self.toast(msg)
            self.reveal_export()
        else:
            self.toast("nothing to export")

    def reveal_export(self, event=None):
        dest = getattr(self, "_last_export", None) or os.path.join(
            config.PROJECTS_DIR, "export")
        os.makedirs(dest, exist_ok=True)
        try:
            subprocess.Popen(["open", "-R", dest])
        except Exception as e:
            self.toast(f"finder: {e}")

    def shutdown(self, e=None):
        self.engine.stop()
        for r in self.rows:
            r.stop()


def main(page: ft.Page):
    page.title = "VerboseSFX — V1"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = BG
    page.padding = 0
    try:
        App(page)
    except Exception:
        import traceback
        err = traceback.format_exc()
        traceback.print_exc()
        try:
            page.controls.clear()
            page.add(ft.Text("BOOT FAILED:\n" + err, color="#FF5555",
                             selectable=True))
            page.update()
        except Exception:
            pass


if __name__ == "__main__":
    from flet import run, AppView
    # FLET_APP_WEB = desktop chrome + web renderer. Native FLET_APP on
    # this Mac (Flet 1.1.4 / Impeller) paints a blank grey surface even
    # when page.add succeeded.
    run(main, view=AppView.FLET_APP_WEB)
