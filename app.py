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
import json
import shutil
import subprocess
import sys
import threading
import time

import flet as ft
import numpy as np

import audio_utils
import config
import engine_client
import history_store
import titles
import voice_client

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

# flet 1.1.4 material buttons default to ~24px side padding, which wraps
# labels inside these fixed-width pills — compact shared style instead.
BTN_STYLE = ft.ButtonStyle(
    padding=ft.Padding.symmetric(horizontal=8, vertical=2))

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
ENGINE_LABELS = ["SA3 · small-sfx (torch)", "MOSS · v2.0 (MLX)",
                 "MUSIC · small-music (torch)", "KOKORO · voice (TTS)"]
ENGINE_LABEL_TO_ID = dict(zip(ENGINE_LABELS, ("sa3", "moss", "music", "kokoro")))

# Static fallback voice list — ENGLISH ONLY (Chad 2026-12-04): the app
# shows American (a*) and British (b*) Kokoro voices; other languages are
# filtered out of both the live list and this fallback. 28 ids = the
# English subset of the local Kokoro-82M server's GET /v1/voices (the
# server still ships 54 across 9 languages — filtering is app-level).
# Parity with the live server's English subset: scripts/check_voice_fallback.py.
VOICE_LANG_WHITELIST = ("a", "b")   # a = American English, b = British English


def english_voices(vids):
    """Keep only English voice ids (first letter a/b)."""
    return [v for v in vids if v[:1] in VOICE_LANG_WHITELIST]


VOICE_FALLBACK = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica",
    "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]
SPEED_LABELS = [f"{s:g}x" for s in config.SPEED_OPTIONS]
# ---------- t9: drag-resize constants ----------
# Optional verification channel (t10): when VRSFX_RESIZE_LOG points at a
# file, every resize-handler state change appends one JSON line there.
# Absent env -> zero overhead, nothing written (normal runs untouched).
RESIZE_LOG_ENV = "VRSFX_RESIZE_LOG"

# Timeline card: fixed 150 at boot, user-resizable via the top-edge
# handle (probe-verified pan semantics: pull UP = grow, dy < 0).
TL_MIN_H = 52
TL_DEFAULT_H = 150
# Prompt text box: min2/max6 at boot, drag handle BELOW the field grows
# it (drag DOWN = more lines). One text line ~= 24 * scale px.
PROMPT_MIN_LINES = 2
PROMPT_MAX_LINES = 30
PROMPT_MAX_LINES_BOOT = 6      # t11: boot max_lines (no sidecar);
                               # _layout_load's per-field default too
PROMPT_LINE_PX = 24
# INPUT panel width: boot = clamp(2/7 of page width) — the old fixed
# expand=2 proportion of a 1280px band — then drag-resizable on the
# INPUT|WORKBENCH border. Clamps keep the WORKBENCH/CONTEXT columns
# usable; apply_scale re-clamps when the window shrinks.
LEFT_MIN_W = 280
LEFT_MAX_W = 720
LEFT_MAX_RATIO = 0.55      # apply_scale: left <= 55% of page width
HANDLE_H = 8               # horizontal (timeline / prompt) handles
HANDLE_W = 6               # vertical (INPUT width) splitter
HANDLE_BG = "#C6A43C"      # ACCENT tint — visible but not loud
HANDLE_HOVER_BG = "#E8D18A"  # reserved for the hover-tint polish hook
# prompt defaults swap per engine — SFX recipe vs speech text vs music (t2)
SFX_HINT = "type a prompt · Enter generates · Shift+Enter new line"
VOICE_HINT = "type speech text · Enter generates · Shift+Enter new line"
MUSIC_HINT = "type a cinematic music prompt · Enter generates · Shift+Enter new line"
SFX_TOOLTIP = ("SFX recipe (measured): 'TrackType: SFX' + core source + "
               "action + mic/production detail, Freesound-caption style; "
               "match duration to the sound — see README")
VOICE_TOOLTIP = ("Kokoro-82M reads the text as speech — plain sentences "
                 "work best; punctuation drives pacing (commas pause, "
                 "periods stop). Voice = language/accent, SPEED = tempo "
                 "multiplier.")
MUSIC_TOOLTIP = ("Cinematic music recipe (m1 probe-verified): genre + mood + BPM "
                 "descriptors — e.g. 'Epic orchestral trailer music, massive taiko "
                 "drums, heroic brass fanfare, rising strings, 120 BPM' for trailer, "
                 "'Dark ambient cinematic underscore, low strings, sparse piano, "
                 "tension, slow build, film score' for underscore. BPM/instrument "
                 "tokens are honored as conditioning text.")


def _same_file(a, b):
    """Byte-identity check (size first, then content) for the library
    collision guard in hist_row — identical content means the durable
    copy already IS this audio, so reuse instead of re-copying."""
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                ca, cb = fa.read(1 << 20), fb.read(1 << 20)
                if ca != cb:
                    return False
                if not ca:
                    return True
    except OSError:
        return False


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
    MAX_LANES = 6   # t6: lane cap (toast at cap, never grows past this)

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
        self._backend = "sa3"
        self._del_all_armed = False
        # t6: multilane timeline. self.lanes is the model; the flat
        # timeline_items property is a backwards-compat alias for
        # lanes[0] so the existing single-lane UI code keeps working.
        self.lanes = [[]]                 # lane 1 = primary list
        self._tl_toasts = []              # last toast() line (test hook)
        self._scale = 1.0
        # t2: generation token — bumped on STOP / engine switch / new job.
        # A stale in-flight generate_voice() result that no longer carries
        # the token at delivery time is discarded (never hits history).
        self._gen_token = 0
        self._sfx_prompt_saved = None  # review fix: SFX prompt survives a
                                       # kokoro round-trip (greeting swap)
        self._voice_list_lock = threading.Lock()  # guards _voice_list
        self._voice_list = None    # None => not fetched yet (lazy on switch)

        self.engine = engine_client.EngineClient(
            device=os.environ.get("VRSFX_DEVICE", "mps"),
            backend=self._backend)
        self.engine.set_sink(self.on_engine_event)
        self.engine.start_worker()

        # t11: persisted UI layout (timeline height / prompt line count /
        # left INPUT panel width). Read BEFORE the controls are built so
        # the values land as the INITIAL state: timeline card height,
        # prompt min_lines = max_lines = lines, left width (+expand=None
        # per t9's boot path). _layout_save() writes the sidecar at every
        # handle's pan_end / the timeline double-tap reset. Missing/
        # corrupt/out-of-range files degrade per-field to defaults
        # (forward compatible: unknown keys ignored).
        self._layout_tl_h, self._layout_lines, self._layout_left_w = \
            self._layout_load()
        if not self._layout_lines_present:
            # t11: no usable prompt_lines in the sidecar -> the
            # historical boot state (min 2 / max 6 lines). A stored
            # prompt_lines restores min_lines = max_lines = lines.
            self._layout_lines = PROMPT_MAX_LINES_BOOT

        # ---------- prompt (the ONE typing layer, R6) ----------
        self.prompt = ft.TextField(
            value="metallic clang, reverb tail",
            hint_text="type a prompt · Enter generates · Shift+Enter new line",
            multiline=True,
            # t11: a stored prompt_lines sets min_lines = max_lines =
            # lines; missing key -> the historical boot state min2/max6.
            min_lines=(self._layout_lines if self._layout_lines_present
                       else PROMPT_MIN_LINES),
            max_lines=self._layout_lines,
            shift_enter=True,
            tooltip="SFX recipe (measured): 'TrackType: SFX' + core source + "
                    "action + mic/production detail, Freesound-caption style; "
                    "match duration to the sound — see README",
            text_size=13, text_style=ft.TextStyle(font_family=MONO, size=13),
            hint_style=ft.TextStyle(size=11, color=MUT),
            filled=True, bgcolor=PANEL,
            border=FIELD_BORDER,
            on_focus=lambda e: self.release_ring(),
            on_blur=lambda e: self.reclaim_ring(),
            on_submit=lambda e: self.generate())
        self.gen_btn = ft.FilledButton(
            content=ft.Text("GENERATE", size=11, font_family=MONO,
                            weight=ft.FontWeight.BOLD, color="#0E0E10"),
            width=90, height=44,
            bgcolor=ACCENT, style=BTN_STYLE,
            on_click=lambda e: self.generate())
        self.stop_btn = ft.FilledTonalButton(
            content=ft.Text("STOP", size=11, font_family=MONO),
            width=64, height=44, style=BTN_STYLE,
            on_click=lambda e: self.stop_all())

        # ---------- knobs (the engine's REAL params only, §5) ----------
        # knob defaults come from config so the constants are the single
        # source of truth; fall back honestly if a value left LENGTHS
        len_default = f"{config.DURATION:g}s"
        if len_default not in LENGTHS:
            len_default = "5s"

        def knob(name, value, items, label_w=58):
            # dropdowns EXPAND across the card (user request 2026-12-04);
            # labels get a fixed column so dropdown edges align. label_w
            # is wider for the voice-preset rows (PRESET/NAME share one
            # column so their controls stay edge-aligned).
            dd = ft.Dropdown(
                value=value, options=[ft.dropdown.Option(i) for i in items],
                expand=True, text_size=11,
                text_style=ft.TextStyle(font_family=MONO, size=11),
                border=FIELD_BORDER)
            row = ft.Row([
                ft.Text(name, size=9, color=MUT, font_family=MONO,
                        width=label_w), dd],
                spacing=4,
                vertical_alignment=ft.CrossAxisAlignment.CENTER)
            return row, dd

        # knob defaults come from config so the constants are the single
        # source of truth; fall back honestly if a value left LENGTHS
        len_default = f"{config.DURATION:g}s"
        if len_default not in LENGTHS:
            len_default = "5s"

        self.eng_row, self.eng_dd = knob("ENGINE", ENGINE_LABELS[0],
                                         ENGINE_LABELS)
        # flet 1.1.4 Dropdown has NO on_change — the selection event is
        # on_select (material/dropdown.py). Assigning on_change was a
        # silent no-op attribute: the knob moved client-side but
        # switch_engine never fired (STEPS/CFG stuck on SA3 values).
        self.eng_dd.on_select = lambda e: self.switch_engine()
        self.eng_row.tooltip = (
            "SA3 = stable-audio-3 small-sfx (torch/MPS, 44.1 kHz stereo, "
            "post-trained — CFG locked to 1.0). MOSS = MOSS-SoundEffect "
            "v2.0 (MLX, 48 kHz mono, weights from the oMLX model dir — "
            "real CFG/steps guidance). MUSIC = stable-audio-3 small-music "
            "(torch/MPS, 44.1 kHz stereo, 30–120 s cinematic cues — genre + "
            "mood + BPM descriptors). KOKORO = Kokoro-82M voice TTS "
            "(separate MLX server on :8770 — the SFX engine host is killed "
            "while it is active; speech text in, spoken wav out).")
        self.len_row, self.len_dd = knob("LEN", len_default, LENGTHS)
        self.steps_row, self.steps_dd = knob("STEPS", "8", ["8"])
        self.var_row, self.var_dd = knob("N", "1", VARIANTS)
        self.cfg_row, self.cfg_dd = knob("CFG", "1.0", ["1.0"])
        self.steps_row.tooltip = (
            "SA3: >8 buys nothing (post-trained ckpt). MOSS: 25–200 — "
            "more steps = slower but finer detail.")
        self.cfg_row.tooltip = (
            "SA3: 1.0 ONLY — measured 2026-12-04: cfg>1 clips the "
            "post-trained ckpt (3.0 pins peaks, 7.0 ~9% of samples at full "
            "scale). MOSS: real guidance, 4.0 default.")
        # fills STEPS/CFG options+defaults for the active backend
        self._apply_backend_knobs()
        self.mode_row, self.mode_dd = knob("SEED-MODE", SEED_MODES[0],
                                           SEED_MODES)
        self.seed_str = ft.TextField(
            value="impact", expand=True, text_size=11,
            text_style=ft.TextStyle(font_family=MONO, size=11),
            border=FIELD_BORDER,
            on_focus=lambda e: self.release_ring(),
            on_blur=lambda e: self.reclaim_ring(),
            tooltip="seed key — same key + seed string replays the same "
                    "rolls (bit-exact on cpu; on mps the roll is "
                    "engine-computed but not bitwise-guaranteed)")

        # ---------- kokoro voice knobs (t2) ----------
        # VOICE options are refilled from GET /v1/voices on every switch
        # to kokoro; the static list only covers the server-down case.
        voice_default = config.KOKORO_DEFAULT_VOICE
        if voice_default not in VOICE_FALLBACK:
            voice_default = VOICE_FALLBACK[0]
        self.voice_row, self.voice_dd = knob(
            "VOICE", voice_default, VOICE_FALLBACK)
        self.voice_row.visible = False   # kokoro-only rows
        self.voice_row.tooltip = (
            "Kokoro voice ID — ENGLISH ONLY (Chad 2026-12-04): a* = "
            "American English, b* = British English; second letter = "
            "gender (f/m). Options refresh from the live server on switch.")
        speed_default = next((l for l, v in zip(SPEED_LABELS,
                                                config.SPEED_OPTIONS)
                              if v == 1.0), "1x")
        self.speed_row, self.speed_dd = knob("SPEED", speed_default,
                                             SPEED_LABELS)
        self.speed_row.visible = False
        self.speed_row.tooltip = "Speech tempo multiplier (0.5–1.5x)."
        # ---------- named voice presets (t3) ----------
        # "Define a voice" = a named voice+speed combo persisted in the
        # params table (source='voice', .data/history.db). PRESET picks one
        # (applies voice+speed to the knobs); NAME + SAVE stores the
        # current combo under that name (same name overwrites). Distinct
        # from the speech-text presets below — that row drives the prompt,
        # this one drives the VOICE/SPEED knobs.
        self.vpreset_row, self.vpreset_dd = knob(
            "PRESET", "— none —", ["— none —"], label_w=70)
        self.vpreset_row.visible = False
        self.vpreset_row.tooltip = (
            "Saved voice presets (name = voice + speed). Picking one "
            "applies it to the VOICE and SPEED knobs; SAVE stores the "
            "current combo under the NAME field (same name overwrites).")
        self.vpreset_map = {}    # preset name -> {"voice":…, "speed":…}
        self.vpreset_name = ft.TextField(
            value="", expand=True, text_size=11, height=36,
            text_style=ft.TextStyle(font_family=MONO, size=11),
            hint_text="name", border=FIELD_BORDER,
            on_focus=lambda e: self.release_ring(),
            on_blur=lambda e: self.reclaim_ring(),
            tooltip="preset name — SAVE stores the current VOICE + SPEED "
                    "under it; an existing name overwrites")
        self.vpreset_save = ft.FilledTonalButton(
            content=ft.Text("SAVE", size=10, font_family=MONO),
            width=64, height=36, style=BTN_STYLE,
            on_click=lambda e: self.save_voice_preset(),
            tooltip="Save the current voice + speed as a named preset")
        self.vpreset_delete = ft.FilledTonalButton(
            content=ft.Text("DEL", size=10, font_family=MONO),
            width=48, height=36, style=BTN_STYLE,
            on_click=lambda e: self.delete_voice_preset(),
            tooltip="Delete the selected preset from the database")
        self.vpreset_name_row = ft.Row(
            [ft.Text("NAME", size=9, color=MUT, font_family=MONO,
                     width=70), self.vpreset_name, self.vpreset_save,
             self.vpreset_delete],
            # NO wrap=True here: flet-web Wrap + expand=True TextField =
            # the field explodes into a full-panel light-gray box and the
            # SAVE/DEL buttons vanish (variant-matrix repro 2026-12-04;
            # V2 no-wrap+height36 renders correctly). Buttons-only rows
            # (GENERATE row) keep wrap — they have no expand field.
            spacing=4,
            vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.vpreset_name_row.visible = False
        self.vpreset_dd.on_select = lambda e: self._apply_voice_preset()
        # NOTE: _load_voice_presets() must run AFTER page.add (below) —
        # it calls .update() on the preset dropdown, which raises
        # RuntimeError on a detached control (same trap as reload_history).
        # The TTS-text defaults below never need a DB read.
        # speech-text presets: quick prompts so a new user can hear a
        # voice without typing (the rows swap hidden SFX knobs out).
        self.preset_row, self.preset_dd = knob("TEXT", "greeting", ["greeting"])
        self.preset_row.visible = False
        self.preset_row.tooltip = (
            "Quick speech-text presets — pick one to fill the prompt, then "
            "GENERATE to hear the voice. Edit the prompt freely afterwards.")
        self.preset_texts = {
            "greeting": ("Hello there — this is Kokoro, speaking from a "
                         "local model on this Mac."),
            "count": ("One, two, three. Testing one two three."),
            "long": ("The quick brown fox jumps over the lazy dog. "
                     "Pack my box with five dozen liquor jugs. "
                     "Sphinx of black quartz, judge my vow."),
        }
        self.preset_dd.options = [
            ft.dropdown.Option(k) for k in ("greeting", "count", "long")]
        self.preset_dd.on_select = lambda e: self._apply_preset()

        self.export_btn = ft.FilledTonalButton(
            content=ft.Text("EXPORT", size=11, font_family=MONO),
            width=76, height=44, style=BTN_STYLE,
            on_click=lambda e: self.export_clips(),
            tooltip="WAV 44.1 + 48k + mp3/m4a into .projects/export, then Finder")
        self.reveal_btn = ft.FilledTonalButton(
            content=ft.Text("FINDER", size=11, font_family=MONO),
            width=76, height=44, style=BTN_STYLE,
            on_click=lambda e: self.reveal_export(),
            tooltip="Reveal last export folder in Finder")
        self.seed_row = ft.Row(
            [ft.Text("SEED", size=9, color=MUT, font_family=MONO,
                     width=58), self.seed_str],
            spacing=4,
            vertical_alignment=ft.CrossAxisAlignment.CENTER)
        # vertical stack — every knob expands across the full card width
        self.knob_row = ft.Column(
            controls=[self.eng_row, self.len_row, self.steps_row,
                      self.var_row, self.cfg_row, self.seed_row,
                      self.mode_row,
                      self.voice_row, self.speed_row, self.vpreset_row,
                      self.vpreset_name_row, self.preset_row],
            spacing=6)

        self.status = ft.Text("engine: warming up…", size=10, color=MUT,
                              font_family=MONO)

        # ---------- t9: prompt-box resize handle (BELOW the field) ----------
        self._pr_start_lines = self._layout_lines
        self._pr_start_y = None
        self.prompt_resize_handle = self._resize_handle(
            horizontal=True,
            on_start=self._pr_pan_start,
            on_update=self._pr_pan_update,
            on_pan_end=self._pr_pan_end,
            tooltip="drag to resize the prompt box (2-30 lines)")

        # ---------- results (center) ----------
        self.lane_list = ft.Column(
            controls=[self.empty_lane()],
            spacing=10, scroll=ft.ScrollMode.AUTO, expand=True)

        # ---------- history (right dock, §7.3) ----------
        self.hist_list = ft.Column(spacing=3, expand=True,
                                   scroll=ft.ScrollMode.AUTO)
        # NOTE: reload_history() must run AFTER page.add (below) — calling
        # it here hit render_history -> hist_list.update() on a detached
        # control (RuntimeError, swallowed silently).

        # expand=True columns — a 1484px fixed band overflows a default
        # macOS window and Flet 1.1.4 paints a blank grey surface.
        # t9: the left panel gets a FIXED width (2/7 of the boot page,
        # clamped) instead of expand=2, so the INPUT|WORKBENCH border
        # carries a drag splitter; mid/right keep expand and absorb the
        # remainder (fixed + expand children coexist in a flet Row).
        self._lw_start_w = None
        self._lw_start_x = None
        boot_w = getattr(page, "width", None) or DESIGN_W
        # t11: a persisted left width wins over the 2/7 default; window
        # rule at boot (<= 55% of page width, same as apply_scale) clamps
        # it so WORKBENCH/CONTEXT never collapse on a narrow window.
        cap_w = boot_w * LEFT_MAX_RATIO
        if self._layout_left_w is not None:
            self._left_w = int(max(LEFT_MIN_W, min(LEFT_MAX_W,
                                                   round(cap_w),
                                                   self._layout_left_w)))
        else:
            self._left_w = int(max(LEFT_MIN_W, min(LEFT_MAX_W,
                                                   round(boot_w * 2.0 / 7.0))))
        self.left = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row([
                        ft.Text("INPUT", size=10, weight=ft.FontWeight.BOLD,
                                color=TXT, font_family=MONO),
                        ft.Text("(this machine)", size=9, color=MUT,
                                font_family=MONO)], spacing=8),
                    self.prompt,
                    self.prompt_resize_handle,
                    ft.Row([self.gen_btn, self.stop_btn, self.export_btn,
                            self.reveal_btn], spacing=8, wrap=True),
                    ft.Divider(color=BORDER, height=1),
                    ft.Text("KNOBS", size=10, weight=ft.FontWeight.BOLD,
                            color=TXT, font_family=MONO),
                    self.knob_row,
                    ft.Divider(color=BORDER, height=1),
                    self.status,
                ],
                spacing=12, expand=True, scroll=ft.ScrollMode.AUTO),
            width=self._left_w, bgcolor=PANEL, padding=16,
            border=ft.Border(right=ft.BorderSide(1, BORDER)))

        # t9: vertical splitter between INPUT and WORKBENCH — drag
        # right/left to resize the left panel (fixed-width left + expand
        # mid/right = the remainder always fills the band).
        self.width_splitter = self._resize_handle(
            horizontal=False,
            on_start=self._lw_pan_start,
            on_update=self._lw_pan_update,
            on_pan_end=self._lw_pan_end,
            tooltip="drag to resize the INPUT panel")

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

        self.del_all_btn = ft.IconButton(
            ft.Icons.DELETE_OUTLINE, icon_size=14, icon_color=MUT,
            on_click=self.delete_all_history,
            tooltip="Delete ALL history + wav files — click twice to confirm")
        self.right = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row([
                        ft.Text("CONTEXT", size=11, weight=ft.FontWeight.BOLD,
                                color=TXT, font_family=MONO),
                        ft.Container(expand=True),
                        self.del_all_btn,
                        ft.IconButton(ft.Icons.REFRESH, icon_size=14,
                                      icon_color=MUT,
                                      on_click=lambda e:
                                      self.reload_history(),
                                      tooltip="reload history")],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.Divider(color=BORDER, height=1),
                    ft.Text("HISTORY — PLAY · FIND · ✕ delete", size=9,
                            color=MUT, font_family=MONO),
                    self.hist_list,
                ],
                spacing=6, expand=True),
            expand=2, padding=14, bgcolor=PANEL,
            border=ft.Border(left=ft.BorderSide(1, BORDER)))

        band = ft.Row(controls=[self.left, self.width_splitter,
                                self.mid, self.right],
                      expand=True, spacing=0,
                      alignment=ft.MainAxisAlignment.START,
                      vertical_alignment=ft.CrossAxisAlignment.STRETCH)

        # ---------- timeline (bottom band, full window width) ----------
        # t7: the band is a VERTICALLY scrolling column of LANE ROWS. The
        # card keeps its FIXED height (150) — the lane column scrolls
        # inside it, so 2..MAX_LANES lanes never clip the band or squeeze
        # the columns above it (a taller card measurably clipped the SEED
        # row in the 1280x800 oracle shot).
        self.tl_total_lbl = ft.Text("0 lanes · 0 clips · 0.0s", size=10,
                                    color=MUT, font_family=MONO)
        self.lane_rows = ft.Column(spacing=4, expand=True,
                                   scroll=ft.ScrollMode.AUTO)
        self.tl_add_lane_btn = ft.FilledTonalButton(
            content=ft.Text("+ LANE", size=10, font_family=MONO),
            width=70, height=30, style=BTN_STYLE,
            on_click=lambda e: self._lane_add(),
            tooltip=f"Add an empty lane (cap {App.MAX_LANES})")
        self.tl_preview_btn = ft.FilledTonalButton(
            content=ft.Text("PREVIEW", size=10, font_family=MONO),
            width=84, height=30, style=BTN_STYLE,
            on_click=lambda e: self._tl_preview(),
            tooltip="Play the combined result (afplay, not saved to history)")
        self.tl_save_btn = ft.FilledButton(
            content=ft.Text("SAVE", size=10, font_family=MONO,
                            color="#0E0E10"),
            width=70, height=30, style=BTN_STYLE,
            bgcolor=ACCENT,
            on_click=lambda e: self._tl_save(),
            tooltip="Combine timeline clips into one 44.1 kHz stereo wav "
                    "(.projects/renders) + history entry")
        self.tl_clear_btn = ft.FilledTonalButton(
            content=ft.Text("CLEAR", size=10, font_family=MONO),
            width=70, height=30, style=BTN_STYLE,
            on_click=lambda e: self._tl_clear(),
            tooltip="Remove every clip from the timeline")
        # t9: the card's top-edge resize handle is created BEFORE the
        # card (first child of its Column; the card clamp includes it).
        self._tl_start_h = float(self._layout_tl_h)
        self._tl_start_y = None
        self.timeline_resize_handle = self._resize_handle(
            horizontal=True,
            on_start=self._tl_pan_start,
            on_update=self._tl_pan_update,
            on_pan_end=self._tl_pan_end,
            on_double_tap=self._tl_resize_reset,
            tooltip="drag up/down to resize · double-click to reset")
        self.timeline_card = ft.Container(
            height=self._layout_tl_h, bgcolor=PANEL,
            padding=ft.Padding.symmetric(vertical=10, horizontal=12),
            border=ft.Border(top=ft.BorderSide(1, BORDER)),
            content=ft.Column(spacing=6, controls=[
                # t9: top-edge resize handle — first child of the card's
                # Column so the card-height clamp INCLUDES the handle;
                # pan up = grow, double-tap resets to 150.
                self.timeline_resize_handle,
                ft.Row([
                    ft.Text("TIMELINE", size=10,
                            weight=ft.FontWeight.BOLD, color=TXT,
                            font_family=MONO),
                    self.tl_total_lbl,
                    ft.Container(expand=True),
                    self.tl_add_lane_btn, self.tl_preview_btn,
                    self.tl_save_btn, self.tl_clear_btn],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER),
                self.lane_rows]))
        self.page.padding = 0
        self.page.add(ft.Column(controls=[band, self.timeline_card],
                                spacing=0, expand=True))
        self.band = band
        self.reload_history()
        self._load_voice_presets()   # after page.add: dropdown now attached
        self._render_timeline()
        self.page.on_resize = self.apply_scale
        self.page.on_keyboard_event = self.on_key
        self.page.on_disconnect = self.shutdown
        self.ring_on = True
        self.apply_scale()
        try:
            self.page.update()
        except Exception:
            pass
        # Review fix (t4 oracle gap): boot straight into a given engine —
        # VRSFX_BOOT_ENGINE=kokoro|sa3|moss|music. The UI oracle uses this to
        # render KOKORO mode for real (it previously screenshotted SA3 mode
        # and labelled it kokoro — byte-identical PNGs).
        boot_engine = os.environ.get("VRSFX_BOOT_ENGINE", "").strip().lower()
        if (boot_engine in ENGINE_LABEL_TO_ID.values()
                and boot_engine != self._backend):
            boot_label = next(l for l, b in ENGINE_LABEL_TO_ID.items()
                              if b == boot_engine)
            try:
                self._do_switch_engine(boot_engine, boot_label)
            except Exception:
                import traceback
                traceback.print_exc()

    # ---------- helpers ----------
    def _resize_handle(self, horizontal, on_start, on_update,
                       on_pan_end=None, on_double_tap=None, tooltip=None):
        """One drag-resize handle (t9, probe-verified pattern).

        horizontal=True  -> a HANDLE_H-tall strip that resizes HEIGHT
                            (timeline card top edge, prompt box bottom);
        horizontal=False -> a HANDLE_W-wide strip that resizes WIDTH
                            (INPUT|WORKBENCH splitter).

        The GestureDetector wraps an inner Container so the hit area is
        the whole strip; pan deltas come from e.global_position (exact
        CSS px on FLET_APP_WEB — probe 2026-12-04). Callers pass the
        pan_start/pan_update callables (they capture their own start
        state); every handler is try/except-guarded so a detached
        control's RuntimeError never propagates into the gesture."""
        w = None if horizontal else HANDLE_W
        h = HANDLE_H if horizontal else None

        def _hover(e):
            # optional polish hook — the hover-tint semantics were not
            # probe-verified; keep the guard so a future tint experiment
            # cannot crash a gesture. No visual change for now.
            pass

        def _start(e):
            try:
                on_start(e)
            except Exception:
                pass

        def _update(e):
            try:
                on_update(e)
            except Exception:
                pass

        def _end(e):
            # t11: ONE layout write per gesture, never mid-drag — pan_end
            # is the only place _layout_save() fires from a drag.
            if on_pan_end is None:
                return
            try:
                on_pan_end(e)
            except Exception:
                pass

        def _double_tap(e):
            if on_double_tap is None:
                return
            try:
                on_double_tap(e)
            except Exception:
                pass

        inner = ft.Container(width=w, height=h, bgcolor=HANDLE_BG,
                             border_radius=2)
        gd = ft.GestureDetector(
            content=inner,
            on_pan_start=_start,
            on_pan_update=_update,
            on_pan_end=_end,
            on_double_tap=_double_tap,
            on_hover=_hover,
            mouse_cursor=(ft.MouseCursor.RESIZE_DOWN if horizontal
                          else ft.MouseCursor.RESIZE_LEFT_RIGHT),
            tooltip=tooltip)
        strip = ft.Container(content=gd, width=w, height=h)
        strip._inner = inner          # hover tint target (test hook)
        strip._gd = gd                # gesture surface (test hook)
        return strip

    def _tl_tl_max_h(self):
        """Timeline card max height: never past the window minus room
        for the band + margins (>= 240 on tiny windows)."""
        page_h = getattr(self.page, "height", None) or DESIGN_H
        return max(240.0, float(page_h) - 300.0)

    # ---------- t11: layout persistence (.data/ui_layout.json sidecar) ----------
    # THREE numbers survive a reboot: timeline card height, prompt line
    # count, left INPUT panel width. This is session-local UI STATE —
    # NOT a preset (those live in the params table, .data/history.db).
    # Read: missing file / corrupt JSON / out-of-range -> per-field
    # defaults, re-clamped to the t9 ranges AND the window rule
    # (left_w <= 55% of page width); unknown keys ignored, missing keys
    # default individually (forward compatible). Write: atomic temp file
    # + os.replace, ONE write per pan_end gesture / double-tap reset;
    # any error is swallowed (layout is convenience, never crash the app).

    def _layout_path(self):
        """config.UI_LAYOUT_PATH unless $VRSFX_UI_LAYOUT redirects it
        (tests sandbox there — never write the real .data during tests)."""
        p = os.environ.get(config.UI_LAYOUT_ENV, "").strip()
        return p or config.UI_LAYOUT_PATH

    def _layout_load(self):
        """(timeline_h, prompt_lines, left_w) for the INITIAL controls.

        left_w is None when no valid left_w key was stored (boot then
        uses the 2/7 default). Every value is clamped to the t9 handle
        ranges; the left width additionally obeys the window rule at
        boot (<= 55% of page.width). Emits a LAYOUT_LOADED line on the
        $VRSFX_RESIZE_LOG channel when that env is set (the oracle's
        no-screenshot verification hook); _resize_log never raises, so
        running it mid-__init__ is safe. Never raises itself — a broken
        sidecar is a non-event, the app just boots at defaults."""
        tl_h = float(TL_DEFAULT_H)
        lines = PROMPT_MAX_LINES_BOOT   # per-field default (no sidecar)
        lines_present = False           # True when the file had prompt_lines
        left_w = None
        file_valid = False   # True only when the sidecar parsed as a dict
        path = self._layout_path()
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict):
                file_valid = True
                # t11: a VALID sidecar restores all three numbers as
                # initial state — prompt min_lines = max_lines = lines
                # (a stored prompt_lines may be lower than the 6 boot
                # default; the clamp below keeps it in [2, 30]).
                v = data.get("timeline_h")
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    tl_h = float(v)
                v = data.get("prompt_lines")
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    lines = int(v)
                    lines_present = True
                v = data.get("left_w")
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    left_w = float(v)
        except Exception:
            pass            # missing / unreadable / corrupt -> defaults
        # re-clamp to the t9 ranges (out-of-range values clamp, not error)
        tl_h = max(TL_MIN_H, min(self._tl_tl_max_h(), tl_h))
        lines = max(PROMPT_MIN_LINES, min(PROMPT_MAX_LINES, lines))
        if left_w is not None:
            page_w = getattr(self.page, "width", None) or DESIGN_W
            cap_w = float(page_w) * LEFT_MAX_RATIO      # window rule
            left_w = max(LEFT_MIN_W, min(LEFT_MAX_W, round(cap_w),
                                         round(left_w)))
        self._layout_file_valid = file_valid
        self._layout_lines_present = lines_present
        self._resize_log("LAYOUT_LOADED", timeline_h=tl_h,
                         prompt_lines=lines,
                         left_w=(None if left_w is None else int(left_w)),
                         path=path)
        return tl_h, lines, (None if left_w is None else int(left_w))

    def _layout_save(self):
        """Persist the three numbers to the sidecar (atomic temp file +
        os.replace). Called at each handle's pan_end and on the timeline
        double-tap reset. Any failure is swallowed with a single toast +
        log line — never crash the app over layout convenience."""
        try:
            state = {
                "timeline_h": round(float(self.timeline_card.height
                                          or TL_DEFAULT_H), 1),
                "prompt_lines": int(self.prompt.max_lines
                                    or PROMPT_MIN_LINES),
                "left_w": round(float(self.left.width or self._left_w), 1),
            }
            path = self._layout_path()
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = path + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(state, f)
            os.replace(tmp, path)
            self._resize_log("LAYOUT_SAVED", **state)
        except Exception as ex:
            try:
                print(f"[sfx] layout save skipped: {ex}")
                self.toast("layout not saved (ignored)")
            except Exception:
                pass

    # --- timeline card height (top-edge handle; pull UP = grow) ---
    def _tl_pan_start(self, e):
        self._tl_start_h = float(self.timeline_card.height
                                 or TL_DEFAULT_H)
        gp = getattr(e, "global_position", None)
        self._tl_start_y = getattr(gp, "y", None) if gp is not None else None

    def _tl_pan_update(self, e):
        gp = getattr(e, "global_position", None)
        gy = getattr(gp, "y", None) if gp is not None else None
        if self._tl_start_y is None or gy is None:
            return
        dy = gy - self._tl_start_y          # pull up -> dy < 0 -> grow
        new_h = max(TL_MIN_H, min(self._tl_tl_max_h(),
                                  self._tl_start_h - dy))
        if abs(new_h - float(self.timeline_card.height or 0)) >= 2:
            self.timeline_card.height = new_h
            self._resize_log("timeline_height", height=new_h)
            try:
                self.timeline_card.update()
            except Exception:
                pass                          # detached control: swallow

    def _tl_resize_reset(self, e=None):
        """Double-click the handle: back to the 150px default."""
        self.timeline_card.height = TL_DEFAULT_H
        self._resize_log("timeline_reset", height=TL_DEFAULT_H)
        self._layout_save()        # t11: reset writes the defaults
        try:
            self.timeline_card.update()
        except Exception:
            pass

    def _tl_pan_end(self, e=None):
        # t11: one write per gesture — never mid-drag
        self._layout_save()

    def _pr_pan_end(self, e=None):
        self._layout_save()

    def _lw_pan_end(self, e=None):
        self._layout_save()

    def _resize_log(self, kind, **kv):
        """Append one JSON line to $VRSFX_RESIZE_LOG if that env is set.

        Verification channel for the live oracles (t10): never raises,
        never writes when the env is absent, so normal runs are untouched.
        """
        path = os.environ.get(RESIZE_LOG_ENV)
        if not path:
            return
        try:
            rec = {"kind": kind, "t": round(time.time(), 3)}
            rec.update(kv)
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    # --- prompt box height (handle below the field; drag DOWN grows) ---
    def _pr_pan_start(self, e):
        try:
            self._pr_start_lines = int(self.prompt.max_lines
                                       or PROMPT_MIN_LINES)
        except (TypeError, ValueError):
            self._pr_start_lines = PROMPT_MIN_LINES
        gp = getattr(e, "global_position", None)
        self._pr_start_y = getattr(gp, "y", None) if gp is not None else None

    def _pr_pan_update(self, e):
        gp = getattr(e, "global_position", None)
        gy = getattr(gp, "y", None) if gp is not None else None
        if self._pr_start_y is None or gy is None:
            return
        dy = gy - self._pr_start_y            # drag DOWN -> dy > 0 -> grow
        scale = float(self._scale or 1.0)
        lines = self._pr_start_lines + int(round(dy / (PROMPT_LINE_PX * scale)))
        lines = max(PROMPT_MIN_LINES, min(PROMPT_MAX_LINES, lines))
        if lines != (self.prompt.max_lines or 0):
            # fixed-height textarea semantics: content scrolls beyond
            self.prompt.min_lines = lines
            self.prompt.max_lines = lines
            self._resize_log("prompt_lines", lines=lines)
            try:
                self.prompt.update()
            except Exception:
                pass

    # --- INPUT panel width (INPUT|WORKBENCH splitter; drag right grows) ---
    def _lw_pan_start(self, e):
        self._lw_start_w = float(self.left.width or self._left_w)
        gp = getattr(e, "global_position", None)
        self._lw_start_x = getattr(gp, "x", None) if gp is not None else None

    def _lw_pan_update(self, e):
        gp = getattr(e, "global_position", None)
        gx = getattr(gp, "x", None) if gp is not None else None
        if self._lw_start_x is None or gx is None:
            return
        dx = gx - self._lw_start_x            # drag right -> dx > 0 -> wider
        new_w = max(LEFT_MIN_W, min(LEFT_MAX_W, self._lw_start_w + dx))
        if abs(new_w - float(self.left.width or 0)) >= 2:
            self._left_w = new_w
            self.left.width = new_w
            self._resize_log("left_width", width=new_w)
            try:
                self.left.update()
            except Exception:
                pass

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
        # t9: when the window shrinks, keep the left panel within 55% of
        # the page width so WORKBENCH/CONTEXT never collapse. The fixed
        # boot width is otherwise preserved across resizes.
        try:
            page_w = float(w)
            cap = page_w * LEFT_MAX_RATIO
            if self.left.width and self.left.width > cap:
                self.left.width = int(max(LEFT_MIN_W, min(LEFT_MAX_W, cap)))
        except (TypeError, ValueError):
            pass
        try:
            self.prompt.text_size = 13 * s
            self.prompt.text_style = ft.TextStyle(font_family=MONO, size=13 * s)
            self.prompt.hint_style = ft.TextStyle(size=11 * s, color=MUT)
            self.seed_str.text_size = 11 * s
            self.seed_str.text_style = ft.TextStyle(font_family=MONO, size=11 * s)
            self.status.size = 10 * s
            for btn, bw in ((self.gen_btn, 90), (self.stop_btn, 64),
                            (self.export_btn, 76), (self.reveal_btn, 76)):
                btn.height = 44 * s
                btn.width = bw * s
                if isinstance(btn.content, ft.Text):
                    btn.content.size = 11 * s
            # timeline buttons were missing from the scale loop — fixed
            # widths at any window size made their labels wrap/clip
            for btn, bw in ((self.tl_add_lane_btn, 70),
                            (self.tl_preview_btn, 84),
                            (self.tl_save_btn, 70),
                            (self.tl_clear_btn, 70)):
                btn.height = 30 * s
                btn.width = bw * s
                if isinstance(btn.content, ft.Text):
                    btn.content.size = 10 * s
            for dd in (self.eng_dd, self.len_dd, self.steps_dd,
                       self.var_dd, self.cfg_dd, self.mode_dd,
                       self.voice_dd, self.speed_dd, self.preset_dd,
                       self.vpreset_dd):
                dd.text_size = 11 * s
                dd.text_style = ft.TextStyle(font_family=MONO, size=11 * s)
            # t3: preset NAME field + SAVE/DEL buttons join the scale loop
            # (fixed-size controls stay fixed while everything else scales)
            self.vpreset_name.text_size = 11 * s
            self.vpreset_name.text_style = ft.TextStyle(
                font_family=MONO, size=11 * s)
            for btn, bw in ((self.vpreset_save, 64), (self.vpreset_delete, 48)):
                btn.height = 36 * s
                btn.width = bw * s
                if isinstance(btn.content, ft.Text):
                    btn.content.size = 10 * s
            if self.rows:
                self.refresh()
            else:
                self.lane_list.controls = [self.empty_lane()]
            self.render_history()
            self._render_timeline()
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
        # recent() layout: 0=id 1=created_at 2=prompt 3=seed 4=path 5=rms
        # 6=ok 7=title (t5 — model-generated name, None until it lands)
        items = []
        for r in self._hist_rows:
            cid = r[0]
            raw_prompt = r[2] or ""
            # label-only truncation with an honest ellipsis; the FULL
            # prompt rides the closures (PLAY restore, timeline chip),
            # the tooltip, and the drag payload — display never loses
            # data (2026-12-05 'original prompt gets cut off' report)
            disp = raw_prompt[:48] + ("…" if len(raw_prompt) > 48 else "")
            title = (r[7] if len(r) > 7 else None) or ""
            path = r[4]
            rms = float(r[5]) if r[5] is not None else 0.0
            ok = bool(r[6])
            s = self._scale
            has_file = bool(path and os.path.isfile(path))
            play = ft.FilledTonalButton(
                content=ft.Text("PLAY", size=10 * s, font_family=MONO),
                width=58 * s, height=28 * s, style=BTN_STYLE,
                disabled=not has_file,
                on_click=lambda e, p=path, t=raw_prompt, m=rms:
                self.from_history(t, p, m, play=True))
            find = ft.FilledTonalButton(
                content=ft.Text("FIND", size=10 * s, font_family=MONO),
                width=50 * s, height=28 * s, style=BTN_STYLE,
                disabled=not has_file,
                on_click=lambda e, p=path: self.reveal_history_file(p),
                tooltip="Reveal this wav in Finder")
            dele = ft.FilledTonalButton(
                content=ft.Text("✕", size=10 * s),
                width=34 * s, height=28 * s, style=BTN_STYLE,
                on_click=lambda e, i=cid, p=path:
                self.delete_history_row(i, p),
                tooltip="Delete this clip from history + its wav file")
            label = ft.GestureDetector(
                expand=True,
                on_tap=lambda e, p=path, t=raw_prompt: self._tl_add(p, t),
                tooltip=(f"{raw_prompt}\n\n" if raw_prompt else "")
                        + "click = add to lane 1 · drag the row onto a "
                        "lane to chain it",
                content=ft.Text(("✗ " if not ok else "") + (title or disp),
                                 size=10 * s,
                                 color=MUT if not ok else TXT,
                                 font_family=MONO))
            row = ft.Row([play, find, dele, label], spacing=5,
                         vertical_alignment=ft.CrossAxisAlignment.CENTER)
            if path and os.path.isfile(path):
                drag = ft.Draggable(content=row, group="sfx-clip")
                drag._payload = {"path": path, "prompt": raw_prompt}
                items.append(drag)
            else:
                items.append(row)
        self.hist_list.controls = items or [
            ft.Text("(empty)", size=10, color=MUT, font_family=MONO)]
        try:
            self.hist_list.update()
        except Exception:
            pass

    # ---------- history delete / reveal ----------
    def delete_history_row(self, clip_id, path=None):
        with self._db_lock:
            gone = history_store.delete_clip(self.hist, clip_id)
        target = gone or path
        removed_file = False
        try:
            if target and os.path.isfile(target):
                os.remove(target)
                removed_file = True
        except OSError:
            pass
        self.reload_history()
        self.toast("deleted clip" + (" + wav file" if removed_file else ""))

    def delete_all_history(self, e=None):
        """Two-click confirm: first click arms the trash icon (red, 4 s
        fuse), second click wipes every row + its durable library wav.
        .cache scratch wavs are left alone — workbench cards reference
        them, and that dir is wipe-anytime by design.

        Scope (t3): CLIPS ONLY. The params table — which holds the named
        voice presets (source='voice') and any parameter presets — is
        deliberately untouched, so History delete-all never destroys a
        voice the user defined."""
        if not self._del_all_armed:
            self._del_all_armed = True
            try:
                self.del_all_btn.icon_color = "#FF5555"
                self.del_all_btn.update()
            except Exception:
                pass
            self.toast("click the trash icon AGAIN to delete ALL history + wavs")
            threading.Timer(4.0, self._disarm_del_all).start()
            return
        self._disarm_del_all()
        with self._db_lock:
            count, paths = history_store.delete_all_clips(self.hist)
        removed = 0
        for p in paths:
            try:
                if p and os.path.isfile(p):
                    os.remove(p)
                    removed += 1
            except OSError:
                pass
        self.reload_history()
        self.toast(f"history cleared — {count} row(s), {removed} wav(s) removed")

    def _disarm_del_all(self):
        self._del_all_armed = False
        try:
            self.del_all_btn.icon_color = MUT
            self.del_all_btn.update()
        except Exception:
            pass

    def reveal_history_file(self, path):
        if path and os.path.isfile(path):
            try:
                subprocess.Popen(["open", "-R", path])
            except Exception as ex:
                self.toast(f"finder: {ex}")
        else:
            self.toast("file no longer on disk")

    # ---------- timeline ----------
    @property
    def timeline_items(self):
        """Backwards-compat alias for the primary lane (t6). The UI code
        written before multilane read/wrote self.timeline_items as one
        flat list; lanes[0] IS that list now. The setter replaces the
        primary lane wholesale (clear-style assignment)."""
        return self.lanes[0]

    @timeline_items.setter
    def timeline_items(self, value):
        self.lanes[0] = list(value)

    def _lane_add(self):
        """t6: add a new empty lane. Returns its index, or None at the
        cap (toast at cap — the cap is honest, never silent)."""
        if len(self.lanes) >= self.MAX_LANES:
            self.toast(f"timeline lane cap ({self.MAX_LANES}) reached")
            return None
        self.lanes.append([])
        self._render_timeline()
        self.toast(f"lane {len(self.lanes)} added")
        return len(self.lanes) - 1

    def _lane_remove(self, i):
        """t6: drop lane i + its chips from the timeline. The chips stay
        on disk and in history (deleting a lane is NOT deleting files);
        toast says how many went."""
        if not (0 <= i < len(self.lanes)):
            return False
        if len(self.lanes) <= 1:
            # never drop the last lane — clear it instead
            n = len(self.lanes[0])
            self.lanes[0] = []
            self._render_timeline()
            self.toast(f"primary lane cleared ({n} clip(s) removed)")
            return True
        dropped = len(self.lanes.pop(i))
        self._render_timeline()
        self.toast(f"lane removed ({dropped} clip(s) — files untouched)")
        return True

    def _tl_on_drop(self, e, lane=0):
        """DragTarget on_accept: flet 1.1.4 Draggable has no data field,
        so the payload rides on the source control (event.src._payload).

        t7: every lane's chip area is its own DragTarget and binds the
        lane index into the handler (closure) — a drop lands in THAT
        lane. lane defaults to 0 (lane 1) for direct/test callers."""
        src = getattr(e, "src", None)
        payload = getattr(src, "_payload", None) if src is not None else None
        if payload:
            self._tl_add(payload.get("path"), payload.get("prompt", ""),
                         lane=lane)

    def _tl_add(self, path, prompt, lane=0):
        if not path or not os.path.isfile(path):
            self.toast("clip file is gone — nothing to add")
            return
        if not (0 <= lane < len(self.lanes)):
            if lane is None or lane < 0:
                lane = 0
            else:
                self.toast(f"lane {lane + 1} does not exist")
                return
        try:
            _chans, dur = audio_utils.read_wav_channels(path)
        except Exception:
            dur = 0.0
        self.lanes[lane].append(
            # FULL prompt stored on the chip (display truncation lives in
            # _tl_chip; the dict must not lose data — 2026-12-05 report)
            {"path": path, "prompt": prompt or "", "dur": dur})
        self._render_timeline()
        n_lane = len(self.lanes[lane])
        self.toast(f"+ timeline lane {lane + 1}: {n_lane} clip(s), "
                   f"{self._tl_total():.1f}s total")

    def _tl_remove(self, i, lane=0):
        """t7: chip x moves WITHIN its own lane (cross-lane moves are a
        parking lot). lane defaults to 0 for pre-t7 callers/tests."""
        if not (0 <= lane < len(self.lanes)):
            return
        if 0 <= i < len(self.lanes[lane]):
            self.lanes[lane].pop(i)
            self._render_timeline()

    def _tl_move(self, i, d, lane=0):
        """t7: < > reorder within one lane only."""
        if not (0 <= lane < len(self.lanes)):
            return
        items = self.lanes[lane]
        j = i + d
        if 0 <= i < len(items) and 0 <= j < len(items):
            (items[i], items[j]) = (items[j], items[i])
            self._render_timeline()

    def _tl_clear(self, lane=None):
        """CLEAR button (no lane arg) = every lane. lane=<i> = that lane
        only (future per-lane controls; the band button stays all-lane)."""
        if lane is None:
            for items in self.lanes:
                items.clear()
        elif 0 <= lane < len(self.lanes):
            self.lanes[lane].clear()
        self._render_timeline()

    def _tl_total(self):
        """Total duration across ALL lanes (t6). Chips live in lanes now;
        the primary-lane alias alone would under-count a multilane mix."""
        return sum(float(it.get("dur") or 0.0)
                   for lane in self.lanes for it in lane)

    def _tl_chip_count(self):
        return sum(len(lane) for lane in self.lanes)

    def _tl_chip(self, i, it, lane=0):
        """One timeline chip — design unchanged from pre-t7 (prompt label,
        dur, < > move, x remove). t7: the buttons act on THIS chip's own
        lane (lane arg), never on a global flat list."""
        s = self._scale
        full_prompt = it.get("prompt") or ""
        chip_label = (f"{i + 1}. " + full_prompt)
        if len(chip_label) > 24:
            chip_label = chip_label[:24] + "…"
        return ft.Container(
            width=170 * s,
            padding=ft.Padding.symmetric(vertical=8, horizontal=6),
            bgcolor=PANEL,
            border=ft.Border.all(1, BORDER), border_radius=6,
            tooltip=full_prompt or None,
            content=ft.Column(spacing=3, controls=[
                ft.Text(chip_label, size=9 * s,
                        color=TXT, font_family=MONO),
                ft.Row(spacing=2, controls=[
                    ft.IconButton(ft.Icons.CHEVRON_LEFT,
                                  icon_size=13 * s, icon_color=MUT,
                                  on_click=lambda e, k=i, ln=lane:
                                  self._tl_move(k, -1, ln)),
                    ft.Text(f"{it['dur']:.1f}s", size=8 * s, color=MUT,
                            font_family=MONO),
                    ft.IconButton(ft.Icons.CHEVRON_RIGHT,
                                  icon_size=13 * s, icon_color=MUT,
                                  on_click=lambda e, k=i, ln=lane:
                                  self._tl_move(k, 1, ln)),
                    ft.IconButton(ft.Icons.CLOSE, icon_size=13 * s,
                                  icon_color="#FF5555",
                                  on_click=lambda e, k=i, ln=lane:
                                  self._tl_remove(k, ln)),
                ],
                    alignment=ft.MainAxisAlignment.CENTER),
            ]))

    def _tl_lane_row(self, i):
        """t7: one lane row = header ("LANE n · k clips · Xs" + small x)
        + a horizontally scrolling chip Row wrapped in THIS lane's own
        DragTarget (group "sfx-clip", same group as the history
        Draggables). The lane index is captured in the on_accept
        closure so a drop lands in this lane; the payload rides on the
        source control (flet 1.1.4 Draggable has no data field)."""
        s = self._scale
        chips = self.lanes[i] if i < len(self.lanes) else []
        chip_ctrls = [self._tl_chip(k, it, i) for k, it in enumerate(chips)]
        if not chips:
            chip_ctrls.append(ft.Container(
                content=ft.Text(
                    "Drop clips here — or click a history row (lands in "
                    "lane 1).",
                    size=9 * s, color=MUT, font_family=MONO),
                padding=ft.Padding.symmetric(vertical=8, horizontal=8),
                bgcolor="#1A1814",
                border=ft.Border.all(1, BORDER), border_radius=6))
        strip = ft.Row(spacing=6, height=84, scroll=ft.ScrollMode.AUTO,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER,
                       controls=chip_ctrls)
        target = ft.DragTarget(
            content=strip, group="sfx-clip",
            on_accept=lambda e, ln=i: self._tl_on_drop(e, lane=ln))
        last = len(self.lanes) <= 1
        # IconButton (not a Text-content button): flet 1.1.4 Button has no
        # text_size — content controls pass through, so the icon carries
        # the scaled size. on_click -> _lane_remove (last lane clears).
        x_btn = ft.IconButton(
            ft.Icons.CLOSE, icon_size=11 * s, icon_color=MUT,
            width=26 * s, height=22 * s,
            on_click=lambda e, k=i: self._lane_remove(k),
            tooltip=("clear lane 1 — chips drop out of the timeline, "
                     "files stay in history" if last else
                     f"remove lane {i + 1} — drops its chips, files stay "
                     "in history"))
        header = ft.Row(
            controls=[
                ft.Text(f"LANE {i + 1} · {len(chips)} "
                        f"{'clip' if len(chips) == 1 else 'clips'} · "
                        f"{sum(float(it.get('dur') or 0.0) for it in chips):.1f}s",
                        size=9 * s, color=MUT, font_family=MONO),
                ft.Container(expand=True),
                x_btn],
            spacing=6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER)
        return ft.Column(spacing=2, controls=[header, target])

    def _render_timeline(self):
        """t7: rebuild EVERY lane row (cheap — chips are few and the
        card band is small). All per-chip / per-lane controls are sized
        from self._scale right here, so a scale change re-renders them
        scaled (the header texts and chip buttons carry scaled sizes)."""
        rows = [self._tl_lane_row(i) for i in range(len(self.lanes))]
        try:
            self.lane_rows.controls = rows
            n_lanes = len(self.lanes)
            self.tl_total_lbl.value = (
                f"{n_lanes} {'lane' if n_lanes == 1 else 'lanes'} · "
                f"{self._tl_chip_count()} "
                f"{'clip' if self._tl_chip_count() == 1 else 'clips'} · "
                f"{self._tl_total():.1f}s")
            self.lane_rows.update()
            self.tl_total_lbl.update()
        except Exception:
            pass

    def _tl_combine(self, items):
        """Backwards-compat wrapper (t6): flat chip list -> one lane.
        Kept for scripts/test_timeline_combine.py and any caller that
        predates the lanes model. Delegates to _tl_combine_lanes."""
        mix, _scaled = self._tl_combine_lanes([list(items)])
        return mix

    def _tl_combine_lanes(self, lanes):
        """t6 multilane mix: per lane concatenate its clips with the
        existing normalization (read_wav_channels + read_sample_rate +
        resample_array to config.SAMPLE_RATE, mono->stereo dup, >2ch
        truncate), pad every lane with zeros to the longest lane, SUM
        the lanes (float32 (N,2)), safety-scale the WHOLE mix when the
        peak exceeds 1.0.

        Returns (mix, scaled): scaled=True means the peak was > 1.0 and
        the entire mix was divided by that peak (caller toasts).
        Lanes with zero readable clips are skipped honestly; if NO lane
        yields anything, raise ValueError("no readable clips") exactly
        like the old flat path."""
        target_sr = config.SAMPLE_RATE
        lane_arrays = []
        for lane in lanes:
            chunks = []
            for it in lane:
                chans, _dur = audio_utils.read_wav_channels(it["path"])
                sr = audio_utils.read_sample_rate(it["path"])
                chans = audio_utils.resample_array(chans, sr, target_sr)
                if not chans:
                    continue
                if len(chans) == 1:
                    chans = [chans[0], chans[0]]      # mono -> stereo
                elif len(chans) > 2:
                    chans = chans[:2]
                chunks.append(np.stack([np.asarray(c, dtype=np.float32)
                                        for c in chans], axis=1))
            if not chunks:
                continue                               # empty lane: skip
            lane_arrays.append(np.concatenate(chunks, axis=0))
        if not lane_arrays:
            raise ValueError("no readable clips in timeline")
        n_max = max(a.shape[0] for a in lane_arrays)
        mix = np.zeros((n_max, 2), dtype=np.float32)
        for a in lane_arrays:
            mix[:a.shape[0]] += a                      # zero-pad + sum
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        scaled = peak > 1.0
        if scaled:
            mix = (mix / np.float32(peak)).astype(np.float32)
        return mix, scaled

    def _tl_save(self):
        # t6: mix across ALL lanes. Missing files are filtered per lane so
        # an empty lane is skipped honestly instead of poisoning the mix.
        live_lanes = []
        skipped = 0
        total_chips = 0
        for lane in self.lanes:
            kept = [it for it in lane
                    if it.get("path") and os.path.isfile(it["path"])]
            skipped += len(lane) - len(kept)
            total_chips += len(lane)
            if kept:
                live_lanes.append(kept)
        if not live_lanes:
            self.toast("timeline is empty — add clips first")
            return
        dest_dir = os.path.join(config.PROJECTS_DIR, "renders")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(dest_dir, f"timeline_{stamp}.wav")
        try:
            combined, scaled = self._tl_combine_lanes(live_lanes)
            os.makedirs(dest_dir, exist_ok=True)
            audio_utils.save_wav(path, combined, config.SAMPLE_RATE)
        except Exception as e:
            self.toast(f"timeline save failed: {type(e).__name__}: {e}")
            return
        total = len(combined) / float(config.SAMPLE_RATE)
        rms_val = audio_utils.rms(combined)
        first_prompt = (live_lanes[0][0].get("prompt") or "").strip()
        # full prompt in the DB row (display truncation happens at render
        # time — save must not lose data, 2026-12-05 report)
        desc = f"TIMELINE ({total_chips}): {first_prompt}"
        with self._db_lock:
            cid = history_store.add_clip(
                self.hist, desc,
                {"engine": "timeline",
                 "lanes": len(live_lanes),
                 "clips": [os.path.basename(it["path"])
                           for lane in live_lanes for it in lane],
                 "total_s": round(total, 2)},
                None, total, path, rms_val)
        self.page.run_thread(self.reload_history)
        if first_prompt:
            # t5: title the mix after its first clip's prompt
            self.page.run_thread(self._title_worker, cid, first_prompt)
        msg = f"saved timeline ({total:.1f}s) → renders/"
        if len(live_lanes) > 1:
            msg += f" · {len(live_lanes)} lanes"
        if scaled:
            msg += " · mix peaked — scaled to 1.0"
        if skipped:
            msg += f" · {skipped} missing file(s) skipped"
        self.toast(msg)
        try:
            subprocess.Popen(["open", "-R", path])
        except Exception:
            pass

    def _tl_preview(self):
        live_lanes = []
        total_chips = 0
        for lane in self.lanes:
            kept = [it for it in lane
                    if it.get("path") and os.path.isfile(it["path"])]
            total_chips += len(lane)
            if kept:
                live_lanes.append(kept)
        if not live_lanes:
            self.toast("timeline is empty — add clips first")
            return
        try:
            combined, scaled = self._tl_combine_lanes(live_lanes)
            path = os.path.join(config.CACHE_DIR, "timeline_preview.wav")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            audio_utils.save_wav(path, combined, config.SAMPLE_RATE)
        except Exception as e:
            self.toast(f"preview failed: {type(e).__name__}: {e}")
            return
        prev = getattr(self, "_tl_preview_proc", None)
        if prev is not None and prev.poll() is not None:
            pass
        elif prev is not None:
            try:
                prev.kill()
            except Exception:
                pass
        cmd = ["/usr/bin/afplay", path] if os.path.exists("/usr/bin/afplay") \
            else ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", path]
        try:
            self._tl_preview_proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            msg = (f"previewing {total_chips} clip(s), "
                   f"{self._tl_total():.1f}s")
            if scaled:
                msg += " · mix peaked — scaled to 1.0"
            self.toast(msg)
        except Exception as e:
            self.toast(f"preview failed: {e}")

    # ---------- engine backend ----------
    def switch_engine(self, event=None):
        self._sync_engine()

    def _sync_engine(self):
        """Make the active backend match what the ENGINE knob shows.
        Fired by the dropdown's on_select AND called from generate() as a
        safety net — a job must never run on a stale backend."""
        label = self.eng_dd.value or ENGINE_LABELS[0]
        backend = ENGINE_LABEL_TO_ID.get(label, "sa3")
        if backend != self._backend:
            self._do_switch_engine(backend, label)

    def _do_switch_engine(self, backend, label):
        if self._busy:
            self.stop_all()  # abort the in-flight job + clear WAIT…
        self._gen_token += 1          # discard any stale voice result
        self.engine.stop()            # frees ~5 GB resident torch (sa3);
                                      # no host exists in kokoro mode
        was_kokoro = self._backend == "kokoro"
        self._backend = backend
        if backend == "kokoro":
            # kokoro = separate HTTP server; no local engine host to run.
            # The sa3/moss client stays alive-but-stopped so switching
            # back never re-pays the checkpoint load (host respawns on the
            # next SFX generate via _ensure_host).
            self._refresh_voice_list()
        else:
            if was_kokoro:
                # back from kokoro: engine client was never replaced —
                # re-point its sink and let the next generate cold-load
                self.engine.set_sink(self.on_engine_event)
                self.engine.start_worker()
            else:
                self.engine = engine_client.EngineClient(
                    device=os.environ.get("VRSFX_DEVICE", "mps"),
                    backend=backend)
                self.engine.set_sink(self.on_engine_event)
                self.engine.start_worker()
        if backend == "kokoro" and not was_kokoro:
            # review fix 2026-12-04: remember the SFX prompt BEFORE the
            # greeting text overwrites it; the switch back restores it
            try:
                self._sfx_prompt_saved = self.prompt.value
            except Exception:
                pass
        # review fix 2026-12-04: keep the ENGINE knob's displayed value in
        # sync even when the switch did NOT come from the dropdown (the
        # VRSFX_BOOT_ENGINE boot hook). A stale knob label makes generate()'s
        # _sync_engine safety net silently flip back to the old backend.
        # In the normal click flow eng_dd.value already equals label, so
        # this is a no-op there.
        try:
            if self.eng_dd.value != label:
                self.eng_dd.value = label
                self.eng_dd.update()
        except Exception:
            pass
        self._set_kokoro_ui(backend == "kokoro")
        if was_kokoro and backend != "kokoro":
            saved = getattr(self, "_sfx_prompt_saved", None)
            if saved is not None:
                try:
                    self.prompt.value = saved
                    self.prompt.update()
                except Exception:
                    pass
        self._apply_backend_knobs()
        self.toast(f"engine: {label}")

    def _set_kokoro_ui(self, on):
        """Show/hide kokoro-only knob rows and swap prompt hint/tooltip."""
        try:
            for row in (self.voice_row, self.speed_row, self.vpreset_row,
                        self.vpreset_name_row, self.preset_row):
                row.visible = on
            for row in (self.len_row, self.steps_row, self.var_row,
                        self.cfg_row, self.seed_row, self.mode_row):
                row.visible = not on
            if on:
                self.prompt.hint_text = VOICE_HINT
                self.prompt.tooltip = VOICE_TOOLTIP
                self.prompt.value = self.preset_texts.get("greeting", "")
            elif self._backend == "music":
                self.prompt.hint_text = MUSIC_HINT
                self.prompt.tooltip = MUSIC_TOOLTIP
            else:
                self.prompt.hint_text = SFX_HINT
                self.prompt.tooltip = SFX_TOOLTIP
            # update controls that exist on the page
            for ctrl in (self.voice_row, self.speed_row, self.vpreset_row,
                         self.vpreset_name_row, self.preset_row,
                         self.len_row, self.steps_row, self.var_row,
                         self.cfg_row, self.seed_row, self.mode_row,
                         self.prompt):
                try:
                    ctrl.update()
                except Exception:
                    pass
        except Exception:
            pass

    def _apply_preset(self, event=None):
        """PRESET dropdown selection: fill the prompt with the preset text."""
        key = self.preset_dd.value or "greeting"
        text = self.preset_texts.get(key, "")
        if text:
            self.prompt.value = text
            try:
                self.prompt.update()
            except Exception:
                pass

    # ---------- named voice presets (t3) ----------
    _VPRESET_NONE = "— none —"

    def _load_voice_presets(self):
        """Read source='voice' presets from the params table into the
        PRESET dropdown + vpreset_map. Runs after page.add (the dropdown
        must be attached for .update()). DB read is lock-guarded; any
        failure degrades to an empty dropdown (kokoro knobs stay usable).
        """
        try:
            with self._db_lock:
                rows = history_store.load_presets(self.hist, limit=100,
                                                  source="voice")
        except Exception:
            rows = []
        m = {}
        names = [self._VPRESET_NONE]
        for name, p, _src in rows:
            voice = p.get("voice") if isinstance(p, dict) else None
            speed = p.get("speed") if isinstance(p, dict) else None
            if not isinstance(voice, str) or not voice:
                continue          # skip malformed rows honestly
            if name in m:
                continue          # legacy dup rows: newest wins (rows are
                                  # created_at DESC, so m already holds it)
            m[name] = {"voice": voice, "speed": speed}
            names.append(name)
        self.vpreset_map = m
        cur = self.vpreset_dd.value or self._VPRESET_NONE
        if cur not in m:
            cur = self._VPRESET_NONE
        try:
            self.vpreset_dd.options = [ft.dropdown.Option(n)
                                       for n in names]
            self.vpreset_dd.value = cur
            self.vpreset_dd.update()
        except Exception:
            pass

    def _apply_voice_preset(self, event=None):
        """PRESET selection: apply the stored voice + speed to the knobs."""
        name = self.vpreset_dd.value or self._VPRESET_NONE
        p = self.vpreset_map.get(name)
        if not p:
            return                # "— none —" (or vanished row): keep knobs
        voice = p.get("voice")
        speed = p.get("speed")
        vids = list(self._voice_list or [])
        voice_applied = False
        if vids and voice in vids:
            self.voice_dd.value = voice
            voice_applied = True
        elif voice and not vids:
            self.voice_dd.value = voice
            voice_applied = True
        if isinstance(speed, (int, float)):
            label = f"{speed:g}x"
            if label in SPEED_LABELS:
                self.speed_dd.value = label
        try:
            self.voice_dd.update()
            self.speed_dd.update()
        except Exception:
            pass
        note = ("" if voice_applied
                else "  (voice not in English list — kept current)")
        self.toast(f"voice preset: {name} · {voice} · {speed}x{note}")

    def _speed_label(self):
        """Current SPEED knob as a float (label like '1.25x' -> 1.25)."""
        label = self.speed_dd.value or "1x"
        try:
            return float(str(label).rstrip("x"))
        except (ValueError, AttributeError):
            return 1.0

    def save_voice_preset(self, event=None):
        """NAME + SAVE: persist the current VOICE + SPEED as a named
        preset (params table, source='voice'). Same name overwrites —
        delete-then-insert, never a stacked duplicate."""
        name = ""
        try:
            name = (self.vpreset_name.value or "").strip()
        except Exception:
            pass
        if not name:
            self.toast("preset: type a name first")
            return
        try:
            voice = self.voice_dd.value or config.KOKORO_DEFAULT_VOICE
        except Exception:
            voice = config.KOKORO_DEFAULT_VOICE
        speed = self._speed_label()
        try:
            with self._db_lock:
                replaced = history_store.upsert_preset(
                    self.hist, name, {"voice": voice, "speed": speed},
                    source="voice")
        except Exception as e:
            self.toast(f"preset save failed: {type(e).__name__}")
            return
        self._load_voice_presets()
        try:
            self.vpreset_dd.value = name
            self.vpreset_dd.update()
        except Exception:
            pass
        self.toast(("preset overwritten: " if replaced
                    else "preset saved: ") + f"{name} · {voice} · {speed}x")

    def delete_voice_preset(self, event=None):
        """DEL: remove the SELECTED preset from the params table. The
        '— none —' entry is not deletable."""
        name = self.vpreset_dd.value or self._VPRESET_NONE
        if name == self._VPRESET_NONE or name not in self.vpreset_map:
            self.toast("preset: select one to delete")
            return
        try:
            with self._db_lock:
                history_store.delete_preset(self.hist, name, source="voice")
        except Exception:
            self.toast("preset delete failed")
            return
        self.vpreset_dd.value = self._VPRESET_NONE
        self._load_voice_presets()
        self.toast(f"preset deleted: {name}")

    def _refresh_voice_list(self):
        """Fetch live voice list from GET /v1/voices; fall back to static.
        English-only (Chad 2026-12-04): a*/b* ids survive, other languages
        are filtered out of the live list before it reaches the dropdown."""
        try:
            vids = english_voices(voice_client.voices())
            if not vids:
                raise ValueError("no english voices in server list")
        except Exception as e:
            self.toast(f"voice list: using fallback ({type(e).__name__})")
            vids = list(VOICE_FALLBACK)
        with self._voice_list_lock:
            self._voice_list = vids
        # preserve current selection if still valid
        cur = self.voice_dd.value or config.KOKORO_DEFAULT_VOICE
        if cur not in vids:
            cur = config.KOKORO_DEFAULT_VOICE if config.KOKORO_DEFAULT_VOICE in vids else vids[0]
        try:
            self.voice_dd.options = [ft.dropdown.Option(v) for v in vids]
            self.voice_dd.value = cur
            self.voice_dd.update()
        except Exception:
            pass

    def _apply_backend_knobs(self):
        """STEPS/CFG/LEN options+defaults per backend — the semantics differ:
        SA3 is adversarially post-trained (CFG locked 1.0, steps>8 useless),
        MOSS is flow-matching (real guidance ~4.0, real steps 25–200),
        MUSIC is a dedicated cinematic checkpoint (steps 25 default, cfg 1.0
        or 3.0 optional — no clipping pathology; 30–120 s duration presets)."""
        if self._backend == "moss":
            steps_default = str(config.MOSS_STEPS_DEFAULT)
            steps_opts = list(config.MOSS_STEPS_OPTIONS)
            cfg_default = f"{config.MOSS_CFG_DEFAULT:.1f}"
            cfg_opts = list(config.MOSS_CFG_OPTIONS)
        elif self._backend == "music":
            steps_default = str(config.MUSIC_STEPS_DEFAULT)
            steps_opts = list(config.MUSIC_STEPS_OPTIONS)
            cfg_default = f"{config.MUSIC_CFG_DEFAULT:.1f}"
            cfg_opts = list(config.MUSIC_CFG_OPTIONS)
        else:
            steps_default = str(config.STEPS)
            steps_opts = [steps_default] + [s for s in ("8", "16", "32")
                                            if s != steps_default]
            cfg_default = f"{config.CFG_SCALE:.1f}"
            cfg_opts = [cfg_default]  # measured: cfg>1 clips post-trained SA3
        if steps_default not in steps_opts:
            steps_opts.insert(0, steps_default)
        if cfg_default not in cfg_opts:
            cfg_opts.insert(0, cfg_default)
        # LEN options swap per backend: music gets 30–120 s presets,
        # other backends keep the SFX LENGTHS
        if self._backend == "music":
            len_opts = list(config.MUSIC_LENGTHS)
            len_default = f"{config.MUSIC_DEFAULT_SECONDS:g}s"
            if len_default not in len_opts:
                len_default = len_opts[0]
        else:
            len_opts = list(LENGTHS)
            len_default = f"{config.DURATION:g}s"
            if len_default not in len_opts:
                len_default = "5s"
        try:
            # Swap LEN dropdown options per backend (music: 30–120 s
            # presets; sa3/moss: the SFX LENGTHS). Unconditional — the
            # options must also swap BACK when leaving music.
            self.len_dd.options = [ft.dropdown.Option(o) for o in len_opts]
            self.len_dd.value = len_default
            try:
                _ = self.len_dd.page
                self.len_dd.update()
            except RuntimeError:
                pass
            self.steps_dd.options = [ft.dropdown.Option(s) for s in steps_opts]
            self.steps_dd.value = steps_default
            self.cfg_dd.options = [ft.dropdown.Option(c) for c in cfg_opts]
            self.cfg_dd.value = cfg_default
            # Only call .update() if controls are attached to a page —
            # during __init__ (line 331) they're not yet added (line 485).
            # .update() on a detached control raises RuntimeError.
            try:
                _ = self.steps_dd.page
                self.steps_dd.update()
                self.cfg_dd.update()
            except RuntimeError:
                # Controls not yet attached to page — skip update, they'll
                # render correctly when page.add() happens at line 485.
                pass
        except Exception:
            import traceback
            traceback.print_exc()  # knob-refresh failures must not be silent

    # ---------- generate ----------
    def read_settings(self):
        dur = float((self.len_dd.value or f"{config.DURATION:g}s").rstrip("s"))
        steps = int(self.steps_dd.value or str(config.STEPS))
        n = int(self.var_dd.value or "1")
        cfg = float(self.cfg_dd.value or f"{config.CFG_SCALE:.1f}")
        mode = "mode-b" if (self.mode_dd.value or "").startswith("B") else "mode-a"
        seed_str = (self.seed_str.value or "impact").strip() or "impact"
        # Seed key uses the engine identity — music clips get their own
        # seed space (config.ENGINE_NAME = sa3-small-sfx for the SFX
        # default, config.MUSIC_ENGINE_NAME = sa3-small-music for music).
        engine_key = config.MUSIC_ENGINE_NAME if self._backend == "music" else config.ENGINE_NAME
        seeds = config.seed_for(seed_str, engine_key, mode, n)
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

    def _clear_rows(self):
        """Stop every workbench row, then clear the list. Dropping rows
        WITHOUT .stop() orphans their afplay children, which keep
        sounding under whatever is played next (2026-12-05: 'history
        play sounds like the workbench clip' bleed)."""
        for r in self.rows:
            try:
                r.stop()
            except Exception:
                pass
        self.rows = []

    def generate(self, event=None):
        prompt = (self.prompt.value or "").strip()
        if not prompt:
            self.toast("type a prompt first")
            return
        if self._busy:
            self.toast("already generating — STOP to abort")
            return
        self._sync_engine()  # knob-selected engine wins, events or no events
        if self._backend == "kokoro":
            self._generate_voice(prompt)
            return
        dur, steps, n, mode, seeds, cfg = self.read_settings()
        self._job = {"prompt": prompt, "dur": dur, "steps": steps,
                     "n": n, "seeds": seeds, "mode": mode, "cfg": cfg}
        self._clear_rows()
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

    # ---------- kokoro voice generate (t2) ----------
    def _generate_voice(self, prompt):
        """Kokoro TTS branch of generate(). Runs the HTTP synthesize on a
        page thread (never blocks the UI thread) and delivers the result
        through the SAME ClipRow/hist_row/timeline/autoplay/title paths as
        the SFX engines — a voice clip is a plain wav on disk.

        Token guard: the token is captured at dispatch and checked on
        delivery. STOP or an engine switch mid-synthesis bumps the token;
        the stale result is discarded (never reaches history) and the wav
        is removed. Synthesis is 1-3 s on M3 Max and voice_client only
        writes the file after the full response body arrives, so there is
        no mid-write partial file to clean — the token check covers the
        whole stale window."""
        self._gen_token += 1
        token = self._gen_token
        voice = self.voice_dd.value or config.KOKORO_DEFAULT_VOICE
        speed_label = self.speed_dd.value or "1x"
        try:
            speed = float(speed_label.rstrip("x"))
        except (ValueError, AttributeError):
            speed = 1.0
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(config.CACHE_DIR, f"voice_{stamp}.wav")
        self._clear_rows()
        self.page.run_thread(self.refresh)
        self.set_busy(True, f"synthesizing · {voice} · {speed_label}")
        self.page.run_thread(self._voice_worker, token, prompt, voice,
                             speed, out_path)

    def _voice_worker(self, token, prompt, voice, speed, out_path):
        """Page thread: blocking HTTP synthesize + delivery under token
        guard. Any exception routes through the same toast/status path as
        an engine error so the UI never sits on WAIT… after a failure."""
        try:
            voice_client.synthesize(
                text=prompt, voice=voice, speed=speed, out_path=out_path,
                timeout=120.0)
        except Exception as e:
            self.page.run_thread(self._voice_result, token, None,
                                 f"{type(e).__name__}: {e}", prompt, voice,
                                 speed, out_path)
            return
        self.page.run_thread(self._voice_result, token, out_path, None,
                             prompt, voice, speed, out_path)

    def _voice_result(self, token, path, err, prompt, voice, speed,
                      out_path):
        """Page thread: deliver (or discard) one synthesize result.

        Token guard: if the token moved (STOP / engine switch / a newer
        generate), the clip is stale — remove the partial file and return
        without touching history or the workbench."""
        if token != self._gen_token:
            try:
                if path and os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
            return
        if err is not None:
            self.set_busy(False)
            self.toast(f"voice error: {err}")
            return
        try:
            _chans, dur = audio_utils.read_wav_channels(path)
            rms_val = audio_utils.rms(
                np.asarray(_chans[0], dtype=np.float32))
        except Exception:
            # undecodable wav (server bug / truncated payload) — fail loudly
            self.set_busy(False)
            self.toast("voice: unreadable wav from server")
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
            return
        self._job = {"prompt": prompt, "voice": voice, "speed": speed,
                     "dur": dur}
        self._clear_rows()
        self.page.run_thread(self.refresh)
        self._add_clip(path, rms_val, False)
        self.set_busy(False)
        self.page.run_thread(self._autoplay)

    def stop_all(self, event=None):
        self._gen_token += 1          # discard stale voice result
        if self._backend == "kokoro":
            # no engine host to kill — playback stop only (t2 spec)
            for r in self.rows:
                r.stop()
            self.set_busy(False, "stopped")
            return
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
            if os.path.abspath(path) == os.path.abspath(durable):
                durable = path
            elif os.path.exists(durable):
                # collision guard (2026-12-05 history bug): a library wav
                # with this name already exists — it may be the audio an
                # OLDER history row points at, so never clobber it. If the
                # content is identical, reuse it; otherwise park the new
                # take under a uniquified name.
                if _same_file(path, durable):
                    pass
                else:
                    stem, ext = os.path.splitext(durable)
                    n = 1
                    while os.path.exists(f"{stem}~{n}{ext}"):
                        n += 1
                    durable = f"{stem}~{n}{ext}"
                    shutil.copy2(path, durable)
            else:
                shutil.copy2(path, durable)
            job = self._job or {}
            # full prompt, NO truncation (2026-12-05 'prompt gets cut
            # off' report): the DB row is the source of truth the history
            # label, tooltip, and PLAY-restore all read — an [:80] cap
            # here lost the tail of every long prompt permanently.
            prompt = (job.get("prompt") or "")
            if job.get("voice"):
                # kokoro voice clip (t2): voice params, no seed — the
                # "duration" was measured from the wav in _voice_result
                params = {"engine": "kokoro-82m", "voice": job.get("voice"),
                          "speed": job.get("speed")}
                seed_val = None
                dur_val = float(job.get("dur") or 0.0)
            else:
                seeds = job.get("seeds") or [None]
                # Music clips record their engine identity separately so
                # history params show sa3-small-music, not sa3-small-sfx.
                engine_id = config.MUSIC_ENGINE_NAME if self._backend == "music" else config.ENGINE_NAME
                params = {"seed": seeds[0],
                          "engine": engine_id,
                          "mode": job.get("mode", config.MODE_DEFAULT),
                          "steps": job.get("steps"), "cfg": job.get("cfg")}
                seed_val = seeds[0]
                dur_val = job.get("dur") or 5.0
            with self._db_lock:
                cid = history_store.add_clip(
                    self.hist, prompt, params, seed_val, dur_val,
                    durable, rms)
            self.page.run_thread(self.reload_history)
            if prompt:
                # t5: name the clip in the background; the row keeps its
                # raw prompt until (unless) the title worker lands one
                self.page.run_thread(self._title_worker, cid, prompt)
        except Exception:
            pass

    def _title_worker(self, clip_id, prompt):
        """t5, on a page thread: small oMLX model -> short clip title.
        Best effort by design — any failure (server down, rambling
        answer, timeout) leaves title NULL and History keeps the raw
        prompt. Never touches the engine."""
        try:
            t = titles.title_for(prompt)
            if not t:
                return
            with self._db_lock:
                history_store.set_title(self.hist, clip_id, t)
            self.reload_history()
        except Exception:
            import traceback
            traceback.print_exc()

    # ---------- keyboard (R10/§7.1 state machine) ----------
    def release_ring(self):
        self.ring_on = False            # typing state: keys go to field

    def reclaim_ring(self):
        self.ring_on = True

    def on_key(self, e):
        if e.key == "F2":
            self.stop_all()
            return
        # shift_enter=True makes the FIELD submit on Enter (verified in
        # installed lib, textfield.py:561); this handler also covers
        # ⌘/Ctrl+Enter when focus is outside the field
        if e.key in ("Enter", "NumpadEnter", "\r") and (
                getattr(e, "meta", False) or getattr(e, "ctrl", False)):
            self.generate()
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
        self._tl_toasts.append(msg)   # t6 test hook: last toast lines
        del self._tl_toasts[:-10]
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
            # stop the CURRENT workbench rows first: dropping them without
            # .stop() orphans their afplay children, which keep sounding
            # under the history clip (the "history play sounds like the
            # workbench clip" report, 2026-12-05)
            self._clear_rows()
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
        self._gen_token += 1          # discard stale voice result
        self.engine.stop()            # no-op in kokoro mode (no host)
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
