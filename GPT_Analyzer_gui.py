# app_gui.py — Tk frontend for backend.py (Schwab + OpenAI)
from __future__ import annotations

import os, json, queue, threading, time, sys, subprocess
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from queue import Queue
# local backend
import GPT_analyzer_backend as be

APP_NAME = "QuantEco GPT (Schwab)"

# ---------- simple settings ----------
SETTINGS_DIR = os.path.join(os.path.expanduser("~"), ".quanteco_gpt")
SETTINGS_PATH = os.path.join(SETTINGS_DIR, "settings.json")

def _load_settings() -> dict:
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
            return d if isinstance(d, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, PermissionError, OSError):
        # File missing, unreadable, or bad JSON — fall back to defaults
        return {}


def _save_settings(d: dict) -> None:
    os.makedirs(SETTINGS_DIR, exist_ok=True)
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    try:
        os.replace(tmp, SETTINGS_PATH)
    except OSError:
        if os.path.exists(SETTINGS_PATH): os.remove(SETTINGS_PATH)
        os.rename(tmp, SETTINGS_PATH)

DARK = {"bg":"#0f1216","panel":"#141922","sunken":"#0c1016","text":"#dfe5ee","muted":"#9aa9bf"}

class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1120x760")
        self.configure(bg=DARK["bg"])
        self._style()

        self.q: Queue[str] = Queue()
        self.telemetry = be.TelemetryStore(stale_s=45)
        self.poller: be.Poller | None = None

        # ---- load settings first
        s = _load_settings()
        remember = bool(s.get("remember", True))

        # prefs (define these BEFORE any use)
        self.var_symbols = tk.StringVar(value=s.get("symbols") or "SPY NVDA QQQ")
        self.var_focus = tk.StringVar(value=s.get("focus") or "SPY")
        self.var_interval = tk.IntVar(value=int(s.get("interval") or 20))
        self.var_model = tk.StringVar(value=s.get("model") or "gpt-5")

        # Schwab + OpenAI
        self.var_app_key = tk.StringVar(
            value=(s.get("schwab_app_key") if remember else os.getenv("SCHWAB_APP_KEY", "")))
        self.var_app_secret = tk.StringVar(
            value=(s.get("schwab_app_secret") if remember else os.getenv("SCHWAB_APP_SECRET", "")))
        self.var_callback = tk.StringVar(
            value=s.get("schwab_callback") or os.getenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182"))
        self.var_token_path = tk.StringVar(
            value=s.get("schwab_token_path") or os.getenv("SCHWAB_TOKEN_PATH", str(Path.home() / "schwab_tokens.json")))
        self.var_openai = tk.StringVar(value=(s.get("openai_key") if remember else os.getenv("OPENAI_API_KEY", "")))
        self.var_remember = tk.BooleanVar(value=remember)

        # ---- now safe to seed telemetry using the defined focus
        self.history = be.HistoryStore()
        focus = (self.var_focus.get().strip() or "SPY").upper()
        seeded = be.seed_telemetry_from_history(self.history, self.telemetry, focus, hours_back=12)
        if seeded:
            self.println(f"[{time.strftime('%H:%M:%S')}] Seeded {seeded} cached 1m bars for {focus}.\n")

        self._build()
        self.after(60, self._pump, ())

    def _style(self):
        s = ttk.Style(self)
        try: s.theme_use("clam")
        except tk.TclError: pass
        s.configure("TFrame", background=DARK["panel"])
        s.configure("Toolbar.TFrame", background=DARK["panel"])
        s.configure("TLabel", background=DARK["panel"], foreground=DARK["text"])
        s.configure("TButton", background=DARK["panel"], foreground=DARK["text"], padding=6)
        s.configure("TEntry", fieldbackground=DARK["sunken"], background=DARK["sunken"],
                    foreground=DARK["text"], insertcolor=DARK["text"])

    def _build(self):
        bar = ttk.Frame(self, style="Toolbar.TFrame"); bar.pack(side="top", fill="x")
        ttk.Label(bar, text="Symbols").pack(side="left", padx=(10,6))
        ttk.Entry(bar, textvariable=self.var_symbols, width=30).pack(side="left")
        ttk.Label(bar, text="Focus").pack(side="left", padx=(10,6))
        ttk.Entry(bar, textvariable=self.var_focus, width=8).pack(side="left")
        ttk.Label(bar, text="Interval(s)").pack(side="left", padx=(10,6))
        ttk.Entry(bar, textvariable=self.var_interval, width=6).pack(side="left")
        ttk.Button(bar, text="Start", command=self.on_start).pack(side="left", padx=10)
        ttk.Button(bar, text="Stop", command=self.on_stop).pack(side="left")
        ttk.Button(bar, text="Restart", command=self.on_restart).pack(side="left", padx=(8,0))

        creds1 = ttk.Frame(self, style="Toolbar.TFrame"); creds1.pack(side="top", fill="x")
        ttk.Label(creds1, text="Schwab App Key").pack(side="left", padx=(10,6))
        ttk.Entry(creds1, textvariable=self.var_app_key, show="•", width=26).pack(side="left")
        ttk.Label(creds1, text="App Secret").pack(side="left", padx=(10,6))
        ttk.Entry(creds1, textvariable=self.var_app_secret, show="•", width=26).pack(side="left")

        creds2 = ttk.Frame(self, style="Toolbar.TFrame"); creds2.pack(side="top", fill="x")
        ttk.Label(creds2, text="Callback URL").pack(side="left", padx=(10,6))
        ttk.Entry(creds2, textvariable=self.var_callback, width=38).pack(side="left")
        ttk.Label(creds2, text="Token Path").pack(side="left", padx=(10,6))
        ttk.Entry(creds2, textvariable=self.var_token_path, width=36).pack(side="left")

        creds3 = ttk.Frame(self, style="Toolbar.TFrame"); creds3.pack(side="top", fill="x")
        ttk.Label(creds3, text="OpenAI key").pack(side="left", padx=(10,6))
        ttk.Entry(creds3, textvariable=self.var_openai, show="•", width=36).pack(side="left")
        ttk.Label(creds3, text="Model").pack(side="left", padx=(10,6))
        ttk.Entry(creds3, textvariable=self.var_model, width=16).pack(side="left")

        ttk.Checkbutton(bar, text="Remember keys", variable=self.var_remember).pack(side="left", padx=(8,6))
        ttk.Button(bar, text="Save", command=self.on_save).pack(side="left", padx=(0,8))

        self.text = tk.Text(self, height=22, wrap="word",
                            bg=DARK["sunken"], fg=DARK["text"], insertbackground=DARK["text"], relief="flat")
        self.text.pack(fill="both", expand=True, padx=10, pady=10)

        qa = ttk.Frame(self, style="Toolbar.TFrame"); qa.pack(side="bottom", fill="x")
        self.var_question = tk.StringVar(value="What’s the current market bias for my focus symbol?")
        self.var_with_ctx = tk.BooleanVar(value=True)
        ttk.Entry(qa, textvariable=self.var_question).pack(side="left", fill="x", expand=True, padx=(10,6), pady=8)
        ttk.Checkbutton(qa, text="Include market context", variable=self.var_with_ctx).pack(side="left", padx=(6,6))
        ttk.Button(qa, text="Ask", command=self.on_ask).pack(side="right", padx=10)

        ana = ttk.Frame(self, style="Toolbar.TFrame"); ana.pack(side="bottom", fill="x")
        ttk.Button(ana, text="Analyze with GPT-5", command=self.on_analyze).pack(side="right", padx=10, pady=8)

        self.bind("<Return>", lambda _e: self.on_ask())

    def println(self, s: str):
        self.text.insert("end", s); self.text.see("end")

    def _pump(self, _args: tuple[object, ...] = ()) -> None:
        try:
            while True:
                chunk = self.q.get_nowait()
                self.println(chunk)
        except queue.Empty:
            pass
        # reschedule (pass empty args tuple again)
        self.after(60, self._pump, ())

    def _mk_provider(self) -> be.SchwabProvider:
        return be.SchwabProvider(
            api_key=self.var_app_key.get().strip(),
            app_secret=self.var_app_secret.get().strip(),
            callback_url=self.var_callback.get().strip(),
            token_path=self.var_token_path.get().strip(),
            timeout=15,
        )

    def on_start(self):
        if self.poller and self.poller.is_alive():
            messagebox.showinfo("Running", "Loop already running."); return
        if not self.var_app_key.get().strip() or not self.var_app_secret.get().strip():
            messagebox.showwarning("Schwab", "Missing Schwab App Key / App Secret."); return
        try:
            provider = self._mk_provider()
        except Exception as e:
            messagebox.showerror("Schwab auth", f"Could not initialize Schwab client:\n{e}")
            return
        symbols = self.var_symbols.get().split()
        focus = (self.var_focus.get() or "SPY").upper()
        interval = int(self.var_interval.get())
        self.poller = be.Poller(
            provider,
            symbols,
            focus,
            interval,
            self.q,
            telemetry=self.telemetry,
            bars_refresh_s=max(150, interval),
            emit_logs=False,  # 👈 keep background polling silent
        )
        self.poller.start()
        self.println(f"[{time.strftime('%H:%M:%S')}] Started — focus={focus}, symbols={symbols}\n")

    def on_stop(self):
        if self.poller:
            self.poller.stop(); self.poller = None
            self.println(f"[{time.strftime('%H:%M:%S')}] Stop requested\n")

    def on_restart(self):
        self.on_save()
        if self.poller and self.poller.is_alive():
            self.poller.stop(); self.poller.join(timeout=1.0)
        py = sys.executable; args = [py] + sys.argv
        self.println(f"[{time.strftime('%H:%M:%S')}] Restarting…\n")
        try:
            os.execv(py, args)
        except OSError:
            try: subprocess.Popen(args, close_fds=(os.name != "nt"))
            finally: os._exit(0)

    def on_ask(self):
        key = self.var_openai.get().strip()
        if not key:
            self.println("[GUI] OpenAI key missing.\n")
            return
        model = (self.var_model.get().strip() or "gpt-5")
        q = (self.var_question.get().strip() or "Hello")

        # clear input
        self.var_question.set("")
        self.println(f"[{time.strftime('%H:%M:%S')}] Q> {q}\n")

        focus = (self.var_focus.get() or "SPY").upper()
        include_ctx = bool(self.var_with_ctx.get())

        free_chat_persona = (
            "You are QuantEcho GPT-5 in FREE-CHAT mode — a friendly, topic-agnostic assistant. "
            "Avoid finance/markets unless the user explicitly asks. "
            "Be crisp and helpful (3–6 sentences or bullets). "
            "You can brainstorm, play short games, do quick planning, or casual talk."
        )

        def worker():
            try:
                prompt = q
                using_ctx = False
                persona = None
                if include_ctx:
                    ctx = self.telemetry.get_context(focus)
                    if ctx:
                        using_ctx = True
                        prompt = f'{q}\n\nTelemetry:\n{ctx}\n'
                    else:
                        self.q.put("[GUI] Telemetry unavailable; proceeding without context.\n")
                        persona = free_chat_persona
                else:
                    persona = free_chat_persona

                ans = be.ask_openai_responses(
                    prompt, model=model, api_key=key, timeout=45,
                    using_market_data=using_ctx, persona=persona
                )
            except Exception as e:
                ans = f"[Ask error] {type(e).__name__}: {e}"
            self.q.put(f"[{time.strftime('%H:%M:%S')}] A> {ans}\n")

        threading.Thread(target=worker, daemon=True).start()

    def on_analyze(self):
        key = self.var_openai.get().strip()
        if not key:
            self.println("[GUI] OpenAI key missing.\n")
            return
        model = self.var_model.get().strip() or "gpt-5"
        focus = (self.var_focus.get() or "SPY").upper()
        include_ctx = bool(self.var_with_ctx.get())
        user_q = (self.var_question.get().strip() or "Let's chat.")

        # clear input
        self.var_question.set("")
        self.println(
            f"[{time.strftime('%H:%M:%S')}] Analyzing {focus} using {model} ({'with context' if include_ctx else 'free chat'})…\n")

        free_chat_persona = (
            "You are QuantEcho GPT-5 in FREE-CHAT mode — a friendly, topic-agnostic assistant. "
            "Do not bring up finance/markets unless asked. "
            "Be concise (3–6 sentences). Offer one optional follow-up when helpful."
        )

        def worker():
            try:
                if include_ctx:
                    ctx = self.telemetry.get_context(focus)
                    if ctx:
                        prompt = (
                            "You are an intraday market assistant.\n"
                            "Given the telemetry below, provide:\n"
                            "1) One-sentence directional bias (bullish/bearish/neutral) with confidence %.\n"
                            "2) 3–5 bullets on key signals (VWAP / RSI / MACD / momentum).\n"
                            "3) One risk to the view and a simple trade idea with stop.\n\n"
                            f"{ctx}\n\n"
                            "Answer crisply."
                        )
                        ans = be.ask_openai_responses(
                            prompt, model=model, api_key=key, timeout=45, using_market_data=True
                        )
                    else:
                        self.q.put("[Analyze] Telemetry unavailable; answering without market context.\n")
                        ans = be.ask_openai_responses(
                            user_q, model=model, api_key=key, timeout=45,
                            using_market_data=False, persona=free_chat_persona
                        )
                else:
                    ans = be.ask_openai_responses(
                        user_q, model=model, api_key=key, timeout=45,
                        using_market_data=False, persona=free_chat_persona
                    )
            except Exception as e:
                ans = f"[Analyze error] {type(e).__name__}: {e}"
            self.q.put(f"[{time.strftime('%H:%M:%S')}] A> {ans}\n")

        threading.Thread(target=worker, daemon=True).start()

    def on_save(self):
        remember = bool(self.var_remember.get())
        d = {
            "symbols": self.var_symbols.get().strip(),
            "focus": self.var_focus.get().strip(),
            "interval": int(self.var_interval.get()),
            "model": self.var_model.get().strip(),
            "schwab_callback": self.var_callback.get().strip(),
            "schwab_token_path": self.var_token_path.get().strip(),
            "remember": remember,
        }
        if remember:
            d["openai_key"] = self.var_openai.get().strip()
            d["schwab_app_key"] = self.var_app_key.get().strip()
            d["schwab_app_secret"] = self.var_app_secret.get().strip()
        else:
            d["openai_key"] = d["schwab_app_key"] = d["schwab_app_secret"] = ""
        try:
            _save_settings(d); self.println(f"[{time.strftime('%H:%M:%S')}] Settings saved.\n")
        except Exception as e:
            messagebox.showerror("Save failed", f"Could not save settings:\n{e}")

if __name__ == "__main__":
    App().mainloop()
