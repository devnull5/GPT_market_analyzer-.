# backend.py — Schwab provider + telemetry + TA + OpenAI helpers + history cache
# cspell:ignore macd vwap rsi schwab oauth

from __future__ import annotations

import json, math, numbers, time, threading, os
from dataclasses import dataclass
from datetime import timezone
from typing import Any, Dict, Iterable, List, Tuple
from queue import Queue
from pathlib import Path

APP_NAME = "QuantEco GPT (Schwab)"


# ============================== Lightweight logging ==============================
def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


# ============================== History cache (JSONL per symbol) =================
HIST_DIR = Path.home() / ".quanteco_gpt" / "history"
HIST_DIR.mkdir(parents=True, exist_ok=True)


class HistoryStore:
    """Append-only JSONL per symbol; de-dup by timestamp. Keeps ~36h by default."""

    def __init__(self, root: Path = HIST_DIR):
        self.root = root

    def _path(self, symbol: str) -> Path:
        return self.root / f"{symbol.upper()}.jsonl"

    def load(self, symbol: str, min_ts_ms: int | None = None) -> list[dict]:
        p = self._path(symbol)
        if not p.exists():
            return []
        out: list[dict] = []
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    t = row.get("t")
                    if isinstance(t, int) and (min_ts_ms is None or t >= min_ts_ms):
                        out.append(row)
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass
        return out

    def merge_and_save(self, symbol: str, bars: list[dict], keep_hours: int = 36) -> None:
        if not bars:
            return
        cutoff = int((time.time() - keep_hours * 3600) * 1000)
        old = self.load(symbol, min_ts_ms=cutoff)
        by_ts = {b["t"]: b for b in old if isinstance(b.get("t"), int)}
        for b in bars:
            t = b.get("t")
            if isinstance(t, int):
                by_ts[t] = b
        merged = [by_ts[k] for k in sorted(by_ts)]
        merged = [b for b in merged if b["t"] >= cutoff]
        p = self._path(symbol)
        tmp = p.with_suffix(".tmp")
        try:
            tmp.write_text("\n".join(json.dumps(b, separators=(",", ":")) for b in merged) + "\n", encoding="utf-8")
            tmp.replace(p)
        except OSError:
            pass


def seed_telemetry_from_history(hist: HistoryStore, tele: 'TelemetryStore', symbol: str, hours_back: int = 12) -> int:
    cutoff_ms = int((time.time() - hours_back * 3600) * 1000)
    cached = hist.load(symbol, min_ts_ms=cutoff_ms)
    tele.update_bars(symbol, cached)
    return len(cached)


# ============================== Session/symbol helpers ============================
REQUEST_FILTER_DROP = {"DXY", "TNX"}  # placeholders we synthesize elsewhere; never query


def normalize_provider_symbols(user_syms: List[str]) -> List[str]:
    """
    - Drop placeholders (DXY/TNX) and $-prefixed pseudo-tickers
    - Drop futures-like roots (starting with '/'), since Schwab retail doesn't return them
    - Keep equities/ETFs and proxies (UUP, IEF, TLT, etc.)
    """
    out: List[str] = []
    for s in user_syms:
        if not s:
            continue
        s = s.strip().upper()
        if s in REQUEST_FILTER_DROP or s.startswith("$"):
            continue
        if s.startswith("/"):
            # futures-like; skip for Schwab retail
            continue
        if s not in out:
            out.append(s)
    return out


from typing import Optional
from datetime import datetime, tzinfo


def _ny_tz() -> Optional[tzinfo]:
    """Best-effort New York tzinfo without broad exceptions."""
    # stdlib first (py>=3.9)
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError  # type: ignore
        try:
            return ZoneInfo("America/New_York")
        except ZoneInfoNotFoundError:
            return None
    except ImportError:
        pass

    # backport fallback
    try:
        from backports.zoneinfo import ZoneInfo, ZoneInfoNotFoundError  # type: ignore
        try:
            return ZoneInfo("America/New_York")
        except ZoneInfoNotFoundError:
            return None
    except ImportError:
        return None


def _is_rth(ts_ms: Optional[int] = None) -> bool:
    """
    Regular Trading Hours (US equities): 09:30–16:00 ET (Mon–Fri).
    If ts_ms is None, use 'now'.
    """
    tz_et = _ny_tz()

    # Choose timestamp
    if ts_ms is None:
        dt = datetime.now(tz=tz_et) if tz_et else datetime.now()
    else:
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=tz_et) if tz_et \
            else datetime.fromtimestamp(ts_ms / 1000)

    # Mon–Fri, 09:30–16:00 ET
    if dt.weekday() >= 5:
        return False
    hhmm = dt.hour * 100 + dt.minute
    return 930 <= hhmm <= 1600


def alias_get(d: dict, *keys):
    for k in keys:
        if (v := d.get(k)) is not None:
            return v
    return None


def _enum(enum_cls, *names):
    if not enum_cls:
        return None
    for n in names:
        for cand in (n, n.upper(), n.lower(), n.capitalize()):
            if hasattr(enum_cls, cand):
                return getattr(enum_cls, cand)
    return None


# ============================== Data classes ==============================
@dataclass
class Quote:
    symbol: str
    last: Optional[float]
    bid: Optional[float]
    ask: Optional[float]
    timestamp_ms: Optional[int]
    total_volume: Optional[float]


@dataclass
class TA:
    vwap: Optional[float]
    rsi14: Optional[float]
    macd: Optional[float]
    macd_signal: Optional[float]
    macd_hist: Optional[float]


# ============================== Math / TA ==============================
def _is_finite(x: Any) -> bool:
    try:
        if isinstance(x, numbers.Real) and not isinstance(x, bool):
            return math.isfinite(float(x))
        return math.isfinite(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


def _coerce_float(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError, OverflowError):
        return None


def ema(values: Iterable[float], period: int) -> List[float]:
    vals = [v for v in values if _is_finite(v)]
    if not vals:
        return []
    k = 2 / (period + 1)
    out: List[float] = []
    e: Optional[float] = None
    for v in vals:
        e = v if e is None else (v - e) * k + e
        out.append(e)
    return out


def rsi14(closes: List[float]) -> Optional[float]:
    if len(closes) < 15:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        chg = closes[i] - closes[i - 1]
        gains.append(max(chg, 0.0))
        losses.append(max(-chg, 0.0))
    period = 14
    if len(gains) < period:
        return None
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
    if al == 0:
        return 100.0
    rs = ag / al
    return 100.0 - (100.0 / (1.0 + rs))


def macd_12269(closes: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if len(closes) < 35:  # 26 + 9
        return None, None, None
    e12, e26 = ema(closes, 12), ema(closes, 26)
    n = min(len(e12), len(e26))
    if n == 0:
        return None, None, None
    line = [e12[-n + i] - e26[-n + i] for i in range(n)]
    sig = ema(line, 9)
    if not sig:
        return None, None, None
    macd_val = line[-1]
    sig_val = sig[-1]
    return macd_val, sig_val, macd_val - sig_val


def vwap_from_bars(bars: List[Dict[str, Any]]) -> Optional[float]:
    pv = 0.0
    vv = 0.0
    for b in bars:
        p = _coerce_float(b.get("close"))
        v = _coerce_float(b.get("volume"))
        if p is None or v is None:
            continue
        pv += p * v
        vv += v
    return (pv / vv) if vv > 0 else None


def compute_ta_from_bars(bars: List[Dict[str, Any]]) -> TA:
    closes = [float(b["close"]) for b in bars if _is_finite(b.get("close"))]
    v = vwap_from_bars(bars)
    r = rsi14(closes) if closes else None
    m, s, h = macd_12269(closes) if closes else (None, None, None)
    return TA(vwap=v, rsi14=r, macd=m, macd_signal=s, macd_hist=h)


def mk_context(symbol: str, quote: Optional[object], ta: TA, bars: List[Dict[str, Any]]) -> str:
    def _fmt(x: Optional[float], nd: int = 2) -> str:
        return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "n/a"

    last = bid = ask = None
    ts = None
    if quote is not None:
        if isinstance(quote, dict):
            last = _coerce_float(quote.get("last", quote.get("px")))
            bid = _coerce_float(quote.get("bid"))
            ask = _coerce_float(quote.get("ask"))
            ts = quote.get("timestamp_ms") or quote.get("timestamp")
            ts = int(ts) if isinstance(ts, (int, float)) else None
        else:
            last = _coerce_float(getattr(quote, "last", None))
            bid = _coerce_float(getattr(quote, "bid", None))
            ask = _coerce_float(getattr(quote, "ask", None))
            tv = getattr(quote, "timestamp_ms", getattr(quote, "timestamp", None))
            ts = int(tv) if isinstance(tv, (int, float)) else None
    stamp = ""
    if isinstance(ts, int):
        dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).astimezone()
        stamp = dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    lines = [
        f"FOCUS: {symbol.upper()}",
        f"Last {_fmt(last)}  Bid {_fmt(bid)}  Ask {_fmt(ask)}  @ {stamp or 'n/a'}",
        f"VWAP {_fmt(ta.vwap)}  RSI14 {_fmt(ta.rsi14)}  MACD {_fmt(ta.macd, 3)}  Sig {_fmt(ta.macd_signal, 3)}  Hist {_fmt(ta.macd_hist, 3)}",
        "Recent 1m bars (last ~60 min, newest last):",
    ]
    for b in (bars[-60:] if len(bars) > 60 else bars):
        t = b.get("t")
        c = _coerce_float(b.get("close"))
        v = _coerce_float(b.get("volume"))
        if isinstance(t, int) and c is not None and v is not None:
            dt = datetime.fromtimestamp(t / 1000, tz=timezone.utc).astimezone()
            lines.append(f"  {dt.strftime('%H:%M')}  close={c:.2f}  vol={int(v)}")
    return "\n".join(lines)


# ============================== Schwab provider ==============================
class SchwabProvider:
    """
    Create a Schwab client from an existing token file.
    Use a separate console helper to create/refresh the token (avoid GUI readline issues).
    """

    def __init__(self, api_key: str, app_secret: str, callback_url: str, token_path: str,
                 timeout: int = 15, *, allow_login_flow: bool = False):
        from schwab.auth import client_from_token_file, client_from_login_flow
        import json
        api_key = api_key.strip()
        app_secret = app_secret.strip()
        callback_url = callback_url.strip()
        token_path = token_path.strip()

        token_errors = (FileNotFoundError, PermissionError, json.JSONDecodeError, OSError, ValueError)

        try:
            self.client = client_from_token_file(
                token_path=token_path, api_key=api_key, app_secret=app_secret
            )
        except token_errors as e:
            if not allow_login_flow:
                raise RuntimeError(
                    f"Schwab token not usable ({e.__class__.__name__}). "
                    "Run a console bootstrap to create the token, then retry."
                ) from e
            self.client = client_from_login_flow(
                api_key=api_key, app_secret=app_secret, callback_url=callback_url, token_path=token_path
            )

        # --- NEW: best-effort disable enum enforcement without broad exceptions
        def _disable_enum_enforcement(obj) -> None:
            if obj is None:
                return
            if hasattr(obj, "enforce_enums"):
                try:
                    setattr(obj, "enforce_enums", False)
                except (AttributeError, TypeError):
                    # Some objects expose the attr but disallow setting
                    pass

        # Apply to likely holders
        _disable_enum_enforcement(self.client)
        api_client = getattr(self.client, "api_client", None)
        configuration = getattr(self.client, "configuration", None)
        _disable_enum_enforcement(api_client)
        _disable_enum_enforcement(configuration)
        if api_client is not None:
            _disable_enum_enforcement(getattr(api_client, "configuration", None))

        self.timeout = int(timeout)

    def get_quotes(self, symbols: List[str]) -> Dict[str, Quote]:
        """
        Fetch quotes per symbol (Schwab), including extended session when available.
        Handles common field variations across schwab-py versions.
        """
        import json
        try:
            from requests.exceptions import RequestException as _ReqErr  # type: ignore
        except ImportError:
            class _ReqErr(Exception):  # dummy so `except _ReqErr:` still type-checks
                pass

        res: Dict[str, Quote] = {}
        to_query = normalize_provider_symbols(symbols or [])
        if not to_query:
            return res

        for sym in to_query:
            sym = sym.upper()

            # Prefer granular endpoint with fields; fall back if this build doesn't support it
            try:
                payload = self.client.get_quote(sym, fields=["quote", "fundamental", "extended"])
            except (TypeError, ValueError, AttributeError):
                payload = self.client.get_quote(sym)
            except _ReqErr:
                continue

            # Some builds return requests.Response; others return dict
            if hasattr(payload, "json"):
                try:
                    data = payload.json()
                except (ValueError, json.JSONDecodeError):
                    continue
            else:
                data = payload

            if not isinstance(data, (dict, list)):
                continue

            # ---- dig out the right sub-payload for this symbol
            if isinstance(data, dict):
                p = (
                        data.get(sym)
                        or (data.get("quotes") or {}).get(sym)
                        or next((row for row in (data.get("quotes") or [])
                                 if isinstance(row, dict) and (row.get("symbol") or row.get("key")) == sym), None)
                        or next((row for row in (data.get("data") or [])
                                 if isinstance(row, dict) and (row.get("symbol") or row.get("key")) == sym), None)
                        or (data if (data.get("symbol") or data.get("key")) == sym else None)
                )
            else:  # list
                p = next(
                    (row for row in data if isinstance(row, dict) and (row.get("symbol") or row.get("key")) == sym),
                    None)

            if not isinstance(p, dict):
                continue

            q = p.get("quote") or {}
            f = p.get("fundamental") or {}
            x = p.get("extended") or {}

            # choose prices depending on session
            in_rth = _is_rth()
            q_last = _coerce_float(alias_get(q, "regularMarketLastPrice", "lastPrice"))
            q_mark = _coerce_float(q.get("mark"))
            q_bid = _coerce_float(alias_get(q, "bidPrice", "bid"))
            q_ask = _coerce_float(alias_get(q, "askPrice", "ask"))

            x_last = _coerce_float(alias_get(x, "lastPrice", "regularMarketLastPrice")) if not in_rth else None
            x_bid = _coerce_float(alias_get(x, "bidPrice", "bid")) if not in_rth else None
            x_ask = _coerce_float(alias_get(x, "askPrice", "ask")) if not in_rth else None

            if in_rth:
                last = q_last if q_last is not None else (
                    q_mark if q_mark is not None else _coerce_float(f.get("closePrice")))
                bid, ask = q_bid, q_ask
            else:
                bid = x_bid if x_bid is not None else q_bid
                ask = x_ask if x_ask is not None else q_ask
                if (bid is not None and ask is not None) and bid > ask:
                    bid, ask = None, None
                if bid is not None and ask is not None:
                    last = None  # use NBBO mid downstream if present
                else:
                    last = x_last if x_last is not None else (q_last if q_last is not None else q_mark)
                    if last is None:
                        last = _coerce_float(f.get("closePrice"))

            # timestamp (ms)
            ts_ms = None
            for c in (
                    q.get("quoteTimeInLong"),
                    q.get("regularMarketTradeTimeInLong"),
                    q.get("tradeTimeInLong"),
                    q.get("time"),
                    q.get("timestamp"),
                    p.get("timestamp"),
                    p.get("datetime"),
                    x.get("quoteTimeInLong"),
                    x.get("tradeTimeInLong"),
            ):
                if isinstance(c, (int, float)):
                    ts_ms = int(c)
                    break

            # stale-last guard during RTH: if last is >90s old, prefer mid
            if ts_ms and _is_rth(ts_ms) and (int(time.time() * 1000) - ts_ms) > 90_000:
                last = None

            total_vol = _coerce_float(
                alias_get(q, "totalVolume", "total_volume", "totalVolumeAllSessions", "regularMarketVolume"))

            res[sym] = Quote(
                symbol=sym,
                last=last,
                bid=bid,
                ask=ask,
                timestamp_ms=ts_ms,
                total_volume=total_vol,
            )
        return res

    def get_today_minute_bars(self, symbol: str, hours_back: int = 8) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Fetch today's 1m candles. Prefer enum-style when available/enforced, then fall back
        to string/int args. Handle both snake_case and camelCase for extended-hours flags.
        Returns (filtered_rows, diagnostics).
        """
        sym = (symbol or "SPY").upper()
        payload: Any = None
        diag_note: Optional[str] = None

        # Helper to call with either need_extended_hours_data or needExtendedHoursData
        def _ph_call(**kw):
            try:
                return self.client.get_price_history(**kw, need_extended_hours_data=True)
            except TypeError:
                # some builds only accept camelCase kw
                return self.client.get_price_history(**kw, needExtendedHoursData=True)

        # ---- Try #1: enum-friendly path (newer libs with enforce_enums)
        ph_cls = getattr(self.client, "PriceHistory", None)
        if ph_cls is not None:
            # Prefer canonical CamelCase; fall back to lowercase if a fork renamed them
            period_enum = getattr(ph_cls, "Period", None) or getattr(ph_cls, "period", None)
            frequency_enum = getattr(ph_cls, "Frequency", None) or getattr(ph_cls, "frequency", None)
            period_type_enum = getattr(ph_cls, "PeriodType", None) or getattr(ph_cls, "period_type", None)
            frequency_type_enum = getattr(ph_cls, "FrequencyType", None) or getattr(ph_cls, "frequency_type", None)

            # Resolve type enums (string fallback) and value enums (int fallback)
            pt = _enum(period_type_enum, "DAY") or "day"
            ft = _enum(frequency_type_enum, "MINUTE") or "minute"
            per = _enum(period_enum, "ONE_DAY", "DAY_1", "DAY1", "ONE") or 1
            freq = _enum(frequency_enum, "ONE_MINUTE", "MINUTE_1", "MINUTE1", "ONE") or 1

            try:
                payload = _ph_call(symbol=sym, period_type=pt, frequency_type=ft, period=per, frequency=freq)
            except (TypeError, AttributeError, ValueError) as e:
                diag_note = f"enum path failed: {type(e).__name__}: {e}"

        # ---- Try #2: plain strings + ints (older libs / no enum enforcement)
        if payload is None:
            try:
                payload = _ph_call(symbol=sym, period_type="day", frequency_type="minute", period=1, frequency=1)
            except (TypeError, AttributeError, ValueError) as e:
                diag_note = (diag_note or "") + (
                    "" if not diag_note else " | ") + f"strings path failed: {type(e).__name__}: {e}"
                payload = None

        # ---- Try #3: strings + minimal args (some variants infer defaults)
        if payload is None:
            try:
                payload = _ph_call(symbol=sym, period_type="day", frequency_type="minute")
            except (TypeError, AttributeError, ValueError) as e:
                diag_note = (diag_note or "") + (
                    "" if not diag_note else " | ") + f"minimal path failed: {type(e).__name__}: {e}"
                payload = {}

        # Normalize requests.Response → dict so we can read 'candles'
        if payload is not None and hasattr(payload, "json"):
            try:
                payload = payload.json()  # may raise ValueError on bad JSON
            except (ValueError, TypeError, AttributeError):
                payload = {}

        # --- normalize candles ---
        rows: List[Dict[str, Any]] = []
        candles: Optional[List[dict]] = None
        first_ts: Optional[int] = None
        last_ts: Optional[int] = None

        if isinstance(payload, dict):
            # Schwab variants: "candles" (canonical), or sometimes "data"/"quotes" lists
            candles = payload.get("candles") or payload.get("data") or payload.get("quotes")
            if isinstance(candles, list):
                for c in candles:
                    if not isinstance(c, dict):
                        continue
                    ts = c.get("datetime")
                    if isinstance(ts, (int, float)):
                        ts_i = int(ts)
                        first_ts = ts_i if first_ts is None else min(first_ts, ts_i)
                        last_ts = ts_i if last_ts is None else max(last_ts, ts_i)
                        rows.append({
                            "t": ts_i,
                            "open": c.get("open"),
                            "high": c.get("high"),
                            "low": c.get("low"),
                            "close": c.get("close"),
                            "volume": c.get("volume"),
                        })

        # --- choose cutoff relative to the session we actually have ---
        tz_et = _ny_tz()

        def _same_trade_day(ts_ms: int) -> bool:
            # Guard non-numeric early
            if not isinstance(ts_ms, (int, float)):
                return False
            try:
                ts_s = float(ts_ms) / 1000.0
                dt_base = datetime.fromtimestamp(ts_s, tz=tz_et) if tz_et else datetime.fromtimestamp(ts_s)
                dt_now = datetime.now(tz=tz_et) if tz_et else datetime.now()
                return dt_base.date() == dt_now.date()
            except (OverflowError, OSError, ValueError):
                # fromtimestamp can raise on out-of-range or bad epoch
                return False

        # If we got only prior-session candles, anchor cutoff to last_ts; else use now
        base_epoch_s: float = time.time()
        if isinstance(last_ts, int) and not _same_trade_day(last_ts):
            base_epoch_s = last_ts / 1000.0

        cutoff_ms = int((base_epoch_s - max(1, int(hours_back)) * 3600) * 1000)
        filtered: List[Dict[str, Any]] = [r for r in rows if isinstance(r.get("t"), int) and r["t"] >= cutoff_ms]

        # Fallback so TA/VWAP have something to chew on when Schwab gives only prior-session data
        if not filtered and rows:
            tail_n = min(60, len(rows))  # ~last hour of 1m bars
            filtered = rows[-tail_n:]
            diag_note = (diag_note or "")
            diag_note += ("" if not diag_note else " | ") + "fallback: last session tail"

        # Build diagnostics (also expose 'empty' flag if present)
        diag: Dict[str, Any] = {
            "payload_type": type(payload).__name__,
            "payload_keys": list(payload.keys()) if isinstance(payload, dict) else None,
            "candles_len_raw": len(candles) if isinstance(candles, list) else None,
            "candles_len_filtered": len(filtered),
            "first_ts_ms": first_ts,
            "last_ts_ms": last_ts,
            "cutoff_ms": cutoff_ms,
            "hours_back": hours_back,
            "empty_flag": bool(payload.get("empty")) if isinstance(payload, dict) else None,
            "note": diag_note,
        }

        # Save a merged window to disk so VWAP/TA can warm up next launch
        try:
            if filtered:
                HistoryStore().merge_and_save(sym, filtered, keep_hours=36)
        except (OSError, ValueError, TypeError) as e:
            log("history save error:", e)

        return filtered, diag


# ============================== Telemetry ==============================
@dataclass
class TelemetrySnapshot:
    symbol: str
    ts_ms: int
    quote: Optional[object]
    bars: List[Dict[str, Any]]
    ta: TA


class TelemetryStore:
    def __init__(self, stale_s: int = 45):
        self._lock = threading.RLock()
        self._snaps: Dict[str, TelemetrySnapshot] = {}
        self._stale_s = int(stale_s)

    def update_quotes(self, quotes: Dict[str, object]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            for sym, q in (quotes or {}).items():
                u = (sym or "").upper()
                prev = self._snaps.get(u)
                self._snaps[u] = TelemetrySnapshot(
                    symbol=u, ts_ms=now_ms, quote=q,
                    bars=(prev.bars if prev else []),
                    ta=(prev.ta if prev else TA(None, None, None, None, None)),
                )

    def snapshot(self, symbol: str) -> Optional[TelemetrySnapshot]:
        sym = (symbol or "").upper()
        with self._lock:
            return self._snaps.get(sym)

    def last_price(self, symbol: str) -> Optional[float]:
        snap = self.snapshot(symbol)
        if not snap or snap.quote is None:
            return None
        q = snap.quote
        try:
            if hasattr(q, "last"):
                v = getattr(q, "last")
            else:
                v = q.get("last", q.get("px")) if isinstance(q, dict) else None
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def update_bars(self, symbol: str, bars: List[Dict[str, Any]]) -> None:
        sym = (symbol or "").upper()
        now_ms = int(time.time() * 1000)
        ta = compute_ta_from_bars(bars or [])
        with self._lock:
            prev = self._snaps.get(sym)
            self._snaps[sym] = TelemetrySnapshot(
                symbol=sym, ts_ms=now_ms, quote=(prev.quote if prev else None),
                bars=(bars or []), ta=ta,
            )

    def get_context(self, symbol: str) -> Optional[str]:
        sym = (symbol or "").upper()
        with self._lock:
            snap = self._snaps.get(sym)
            if not snap: return None
            return mk_context(sym, snap.quote, snap.ta, snap.bars)


# ============================== Poller ==============================
class Poller(threading.Thread):
    def __init__(
            self,
            provider: SchwabProvider,
            symbols: List[str],
            focus: str,
            interval: int,
            out_queue: Queue[str],
            telemetry: TelemetryStore,
            bars_refresh_s: int = 150,
            emit_logs: bool = False,  # <— NEW: default to silent
    ):
        super().__init__(daemon=True)
        self.provider = provider
        self.symbols = [s.upper() for s in symbols]
        self.focus = (focus or "SPY").upper()
        self.interval = max(1, int(interval))
        self.q: Queue[str] = out_queue
        self.telemetry = telemetry
        self._stop = threading.Event()
        self._next_bars_at = 0.0
        self._bars_refresh_s = int(bars_refresh_s)
        self.last_focus: Optional[float] = None
        self._emit_logs = bool(emit_logs)

    def stop(self) -> None:
        self._stop.set()

    def println(self, s: str) -> None:
        if self._emit_logs:  # <— NEW
            self.q.put(f"[{time.strftime('%H:%M:%S')}] {s}\n")

    def _refresh_bars(self):
        try:
            bars, diag = self.provider.get_today_minute_bars(self.focus, hours_back=1)
        except Exception as e:
            self.println(f"Bars error: {type(e).__name__}: {e}")
            self._next_bars_at = time.monotonic() + max(self._bars_refresh_s, 600)
            return

        self.telemetry.update_bars(self.focus, bars)
        self._next_bars_at = time.monotonic() + (self._bars_refresh_s if bars else max(self._bars_refresh_s, 600))

        if bars:
            last_t = bars[-1]["t"]
            ts = datetime.fromtimestamp(last_t / 1000, tz=timezone.utc).astimezone()
            stale = "(last session)" if ts.date() != datetime.now().astimezone().date() else ""
            self.println(f"Bars: {self.focus} {len(bars)}×1m (through {ts:%Y-%m-%d %H:%M %Z} {stale})")
        else:
            def fmt_ms(ms):
                if not isinstance(ms, int): return "n/a"
                return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

            self.println(
                "Bars: none — diagnostics:\n"
                f"  payload={diag.get('payload_type')} keys={diag.get('payload_keys')}\n"
                f"  candles: raw={diag.get('candles_len_raw')} filtered={diag.get('candles_len_filtered')}\n"
                f"  window: first={fmt_ms(diag.get('first_ts_ms'))} last={fmt_ms(diag.get('last_ts_ms'))}\n"
                f"  cutoff: {fmt_ms(diag.get('cutoff_ms'))} (hours_back={diag.get('hours_back')})\n"
                f"  note: {diag.get('note') or '-'}"
            )

    def run(self) -> None:
        self.println(f"Polling loop started — Schwab, focus={self.focus} symbols={self.symbols}")
        while not self._stop.is_set():
            loop_start = time.monotonic()
            # Quotes
            try:
                quotes = self.provider.get_quotes([self.focus] + [s for s in self.symbols if s != self.focus])
            except Exception as e:
                self.println(f"Quotes error: {type(e).__name__}: {e}")
                quotes = {}
            if quotes:
                self.telemetry.update_quotes(quotes)

            px = self.telemetry.last_price(self.focus)
            if px is not None:
                prev = self.last_focus
                self.last_focus = px
                if prev is None:
                    self.println(f"Prices: {self.focus}={px:.2f}")
                else:
                    pct = (px - prev) / prev if prev else 0.0
                    if abs(pct) >= 0.001:
                        self.println(f"Prices: {self.focus}={px:.2f} ({pct:+.2%})")

            # Bars
            if loop_start >= self._next_bars_at:
                self._refresh_bars()

            # Sleep in small chunks for responsiveness
            for _ in range(int(self.interval * 10)):
                if self._stop.is_set(): break
                time.sleep(0.1)
        self.println("Polling loop stopped")


# ============================== OpenAI helpers ==============================
from typing import Optional, Dict, Any


def ask_openai_responses(
        question: str,
        model: str,
        api_key: str,
        timeout: int = 45,
        using_market_data: bool = False,
        persona: Optional[str] = None,
) -> str:
    import urllib.request, urllib.error

    app_name = globals().get("APP_NAME") or "QuantEcho"
    q_text: str = (question or "").strip()

    def _headers() -> Dict[str, str]:
        org = os.getenv("OPENAI_ORG") or os.getenv("OPENAI_ORGANIZATION") or ""
        proj = os.getenv("OPENAI_PROJECT") or ""
        h: Dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": app_name,
            "Accept": "application/json",
        }
        if org:
            h["OpenAI-Organization"] = org
        if proj:
            h["OpenAI-Project"] = proj
        return h

    def _http_json(url: str, json_body: Dict[str, Any]) -> Dict[str, Any]:
        payload = json.dumps(json_body).encode("utf-8")  # bytes is correct for urllib.request.Request(data=...)
        req = urllib.request.Request(url, data=payload, headers=_headers(), method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            req_id = resp.headers.get("x-request-id")
            data: Dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            if req_id:
                data["_request_id"] = req_id
            return data

    def _extract_from_responses(resp: Dict[str, Any]) -> str:
        # 1) direct convenience field
        txt = resp.get("output_text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip()

        # 2) nested “response.output_text”
        inner = resp.get("response")
        if isinstance(inner, dict):
            t2 = inner.get("output_text")
            if isinstance(t2, str) and t2.strip():
                return t2.strip()

        # 3) walk the generic “output” shape (list or dict)
        def _from_items(items: Any) -> Optional[str]:
            chunks: list[str] = []
            if isinstance(items, list):
                for seg in items:
                    if isinstance(seg, dict):
                        text_piece = seg.get("text") or seg.get("content") or seg.get("output_text")
                        if isinstance(text_piece, str) and text_piece.strip():
                            chunks.append(text_piece.strip())
            return "\n".join(chunks).strip() if chunks else None

        out = resp.get("output")
        if isinstance(out, list):
            merged: list[str] = []
            for block in out:
                if not isinstance(block, dict):
                    continue
                content = block.get("content")
                if isinstance(content, list):
                    got = _from_items(content)
                    if got:
                        merged.append(got)
                else:
                    flat = block.get("text") or block.get("content")
                    if isinstance(flat, str) and flat.strip():
                        merged.append(flat.strip())
            if merged:
                return "\n".join(merged).strip()
        elif isinstance(out, dict):
            content_list = out.get("content")
            if isinstance(content_list, list):
                got2 = _from_items(content_list)
                if got2:
                    return got2

        # 4) last ditch: any top-level stringy fields
        for key in ("text", "message", "output"):
            maybe = resp.get(key)
            if isinstance(maybe, str) and maybe.strip():
                return maybe.strip()

        return ""

    def _extract_from_chat(resp: Dict[str, Any]) -> str:
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content.strip()
        return ""

    lower = (model or "").lower()
    use_responses = lower.startswith("gpt-5") or lower.startswith("o5")

    try:
        if use_responses:
            # System instructions for Responses API
            if using_market_data:
                instructions = (
                    "You are QuantEcho GPT-5 — analyze telemetry (price, VWAP, RSI, MACD, volume). "
                    "Return timestamped summary, bias+confidence, 3–5 drivers, and key levels."
                )
            else:
                instructions = ((persona or "").strip() or
                                "You are QuantEcho GPT-5 in FREE-CHAT mode — a friendly, topic-agnostic assistant. "
                                "Unless the user explicitly asks about markets/trading, do NOT bring up finance. "
                                "Keep replies concise (3–6 sentences or bullets). "
                                "Ask at most one short follow-up only if it clearly helps."
                                )

            resp_body = {
                "model": model,
                "instructions": instructions,
                "input": [{"role": "user", "content": [{"type": "input_text", "text": q_text}]}],
                "max_output_tokens": 700,
            }
            ans = _extract_from_responses(_http_json("https://api.openai.com/v1/responses", resp_body)).strip()

            # Fallback to Chat Completions ONCE if blank
            if not ans:
                chat_body = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": q_text},
                    ],
                    "max_tokens": 700,
                    "temperature": 0.3,
                }
                try:
                    alt = _extract_from_chat(_http_json("https://api.openai.com/v1/chat/completions", chat_body))
                    if alt.strip():
                        ans = alt.strip()
                except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError):
                    pass  # keep ans as is

        else:
            # Chat Completions path
            sys_prompt = (
                (persona or "").strip()
                if (not using_market_data and (persona or "").strip())
                else (
                    "You are QuantEcho GPT-5 in FREE-CHAT mode — a friendly, topic-agnostic assistant. "
                    "Unless the user explicitly asks about markets/trading, do NOT bring up finance. "
                    "Keep replies concise (3–6 sentences or bullets). Ask at most one short follow-up."
                    if not using_market_data
                    else "You are an intraday market assistant. Be crisp and actionable."
                )
            )

            chat_body2 = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": q_text},
                ],
                "max_tokens": 700,
                "temperature": 0.3,
            }
            ans = _extract_from_chat(_http_json("https://api.openai.com/v1/chat/completions", chat_body2)).strip()

    except urllib.error.HTTPError as http_err:
        raw = http_err.read()
        detail = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        try:
            payload_json = json.loads(detail)
            err_obj = payload_json.get("error")
            err_msg = (err_obj.get("message") if isinstance(err_obj, dict) else payload_json.get("message")) or ""
        except json.JSONDecodeError:
            err_msg = detail.strip() or getattr(http_err, "reason", "") or str(http_err)
        if not err_msg:
            err_msg = getattr(http_err, "reason", "") or str(http_err)
        ans = f"[OpenAI HTTP {http_err.code}] {err_msg}"

    except urllib.error.URLError as url_err:
        reason = getattr(url_err, "reason", None)
        ans = f"[OpenAI Network] {reason or str(url_err)}"

    except (json.JSONDecodeError, UnicodeDecodeError) as parse_err:
        ans = f"[OpenAI Parse] {type(parse_err).__name__}: {parse_err}"

    # Single exit: ensures ans is used and always str
    return ans if ans else "(no answer)"






