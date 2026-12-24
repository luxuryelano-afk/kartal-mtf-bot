import os
import json
import time
import requests
import pandas as pd
import numpy as np

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
STATE_FILE = "state.json"

INIT_CAPITAL = 600.0
LEVERAGE = 10
MARGIN_PCT = 5.0
TOP_N = 100
FALLBACK_RR = 2.0
SL_LOOKBACK = 30

OKX_BASE = "https://www." + "okx.com"
TG_API = "https://api." + "telegram.org/bot"

def detect_chat_id(state):
    if state.get("chat_id"):
        return str(state["chat_id"])
    if not TELEGRAM_TOKEN:
        return None
    try:
        url = f"{TG_API}{TELEGRAM_TOKEN}/getUpdates"
        resp = requests.get(url, timeout=15).json()
        for item in reversed(resp.get("result", [])):
            msg = item.get("message") or item.get("channel_post") or item.get("my_chat_member")
            if msg and "chat" in msg:
                cid = str(msg["chat"]["id"])
                state["chat_id"] = cid
                return cid
    except Exception as e:
        print("Chat ID bulma hatasi:", e)
    return None

def send_telegram(text, chat_id):
    if not TELEGRAM_TOKEN or not chat_id:
        print("Token veya Chat ID eksik!")
        return
    url = f"{TG_API}{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=15)
    except Exception as e:
        print("Telegram gonderim hatasi:", e)

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"chat_id": None, "balance": INIT_CAPITAL, "tp_count": 0, "sl_count": 0, "positions": {}}

def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

def get_top_symbols(limit=100):
    url = f"{OKX_BASE}/api/v5/market/tickers"
    resp = requests.get(url, params={"instType": "SWAP"}, timeout=15).json()
    items = resp.get("data", [])
    usdt_pairs = [x for x in items if x["instId"].endswith("-USDT-SWAP")]
    usdt_pairs.sort(key=lambda x: float(x.get("volCcy24h", 0)) * float(x.get("last", 0)), reverse=True)
    return [x["instId"] for x in usdt_pairs[:limit]]

def get_klines(inst_id, bar, limit=150):
    url = f"{OKX_BASE}/api/v5/market/candles"
    params = {"instId": inst_id, "bar": bar, "limit": limit}
    resp = requests.get(url, params=params, timeout=15).json()
    data = list(reversed(resp.get("data", [])))
    df = pd.DataFrame(data, columns=["ts", "open", "high", "low", "close", "vol", "volCcy", "volCcyQuote", "confirm"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return df

def rma(series, length):
    return series.ewm(alpha=1/length, adjust=False).mean()

def calc_adx_di(df, length=14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
    atr = rma(tr, length)
    di_plus = 100 * rma(pd.Series(plus_dm, index=df.index), length) / atr
    di_minus = 100 * rma(pd.Series(minus_dm, index=df.index), length) / atr
    return di_plus, di_minus

def calc_macd(df, fast=12, slow=26, sig=9):
    macd = df["close"].ewm(span=fast, adjust=False).mean() - df["close"].ewm(span=slow, adjust=False).mean()
    signal = macd.ewm(span=sig, adjust=False).mean()
    return macd, signal

def calc_rsi(df, length=14):
    delta = df["close"].diff()
    avg_gain = rma(delta.clip(lower=0), length)
    avg_loss = rma(-delta.clip(upper=0), length)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)
def get_daily_liquidity_targets(df_1d, pivot_len=15):
    highs, lows = df_1d["high"].values, df_1d["low"].values
    close_now = df_1d["close"].iloc[-1]
    last_high, last_low = None, None
    for i in range(pivot_len, len(df_1d) - pivot_len):
        if highs[i] == np.max(highs[i - pivot_len : i + pivot_len + 1]):
            last_high = highs[i]
        if lows[i] == np.min(lows[i - pivot_len : i + pivot_len + 1]):
            last_low = lows[i]
    if last_high is not None and close_now > last_high:
        last_high = None
    if last_low is not None and close_now < last_low:
        last_low = None
    return last_high, last_low

def get_swing_sl(df_5m, direction, lookback=SL_LOOKBACK):
    # Sinyal mumu (-2) dahil son 30 mumun kesin dip veya tepe fitil ucu
    sub = df_5m.iloc[-1 - lookback : -1]
    if len(sub) == 0:
        return None
    if direction == "LONG":
        return float(sub["low"].min())
    else:
        return float(sub["high"].max())

def clean_sym(inst_id):
    return inst_id.replace("-USDT-SWAP", "USDT")

def close_existing_on_new_signal(state, inst_id, close_price, chat_id):
    if inst_id not in state["positions"]:
        return
    pos = state["positions"][inst_id]
    entry, qty = pos["entry"], pos["qty"]
    sym = clean_sym(inst_id)
    pnl = (close_price - entry) * qty if pos["dir"] == "LONG" else (entry - close_price) * qty
    state["balance"] += pnl
    if pnl > 0:
        state["tp_count"] += 1
        status_txt = f"🔄 YENİ SİNYALDE KAPATILDI (+${pnl:.2f})"
    else:
        state["sl_count"] += 1
        status_txt = f"🔄 YENİ SİNYALDE KAPATILDI (-${abs(pnl):.2f})"
    send_telegram(
        f"{status_txt}\n"
        f"🪙 Coin: #{sym}.P\n"
        f"💰 Yeni Güncel Kasa: ${state['balance']:.2f}\n"
        f"📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL",
        chat_id
    )
    del state["positions"][inst_id]

def check_open_positions(state, chat_id):
    closed = []
    for inst_id, pos in state["positions"].items():
        try:
            df = get_klines(inst_id, "5m", limit=5)
            r_high, r_low = df["high"].iloc[-2:].max(), df["low"].iloc[-2:].min()
            entry, sl, tp, qty = pos["entry"], pos["sl"], pos["tp"], pos["qty"]
            sym = clean_sym(inst_id)
            if pos["dir"] == "LONG":
                if r_low <= sl:
                    pnl = (sl - entry) * qty
                    state["balance"] += pnl
                    state["sl_count"] += 1
                    send_telegram(f"❌ STOP-LOSS OLDU (-${abs(pnl):.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Güncel Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                    closed.append(inst_id)
                elif r_high >= tp:
                    pnl = (tp - entry) * qty
                    state["balance"] += pnl
                    state["tp_count"] += 1
                    send_telegram(f"✅ TP VURULDU! (+${pnl:.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Güncel Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                    closed.append(inst_id)
            elif pos["dir"] == "SHORT":
                if r_high >= sl:
                    pnl = (entry - sl) * qty
                    state["balance"] += pnl
                    state["sl_count"] += 1
                    send_telegram(f"❌ STOP-LOSS OLDU (-${abs(pnl):.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Güncel Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                    closed.append(inst_id)
                elif r_low <= tp:
                    pnl = (entry - tp) * qty
                    state["balance"] += pnl
                    state["tp_count"] += 1
                    send_telegram(f"✅ TP VURULDU! (+${pnl:.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Güncel Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                    closed.append(inst_id)
        except Exception as e:
            print(f"{inst_id} kontrol hatasi:", e)
    for inst_id in closed:
        del state["positions"][inst_id]

def main():
    state = load_state()
    chat_id = detect_chat_id(state)
    check_open_positions(state, chat_id)

    symbols = get_top_symbols(TOP_N)
    print(f"Taranan coin sayisi: {len(symbols)}")
    new_signals = []

    for inst_id in symbols:
        try:
            df_5m = get_klines(inst_id, "5m", limit=100)
            if len(df_5m) < 40:
                continue
            di_p, di_m = calc_adx_di(df_5m, 14)
            macd, sig = calc_macd(df_5m, 12, 26, 9)
            rsi_5m = calc_rsi(df_5m, 14)
            rsi_sma = rsi_5m.rolling(14).mean()
            c_idx, p_idx = -2, -3

            di_up = (di_p.iloc[p_idx] <= di_m.iloc[p_idx]) and (di_p.iloc[c_idx] > di_m.iloc[c_idx])
            macd_up = (macd.iloc[p_idx] <= sig.iloc[p_idx]) and (macd.iloc[c_idx] > sig.iloc[c_idx])
            rsi_bull = (rsi_5m.iloc[c_idx] > 50) and (rsi_5m.iloc[c_idx] > rsi_sma.iloc[c_idx])

            di_dn = (di_p.iloc[p_idx] >= di_m.iloc[p_idx]) and (di_p.iloc[c_idx] < di_m.iloc[c_idx])
            macd_dn = (macd.iloc[p_idx] >= sig.iloc[p_idx]) and (macd.iloc[c_idx] < sig.iloc[c_idx])
            rsi_bear = (rsi_5m.iloc[c_idx] < 50) and (rsi_5m.iloc[c_idx] < rsi_sma.iloc[c_idx])

            if not ((di_up and macd_up and rsi_bull) or (di_dn and macd_dn and rsi_bear)):
                continue

            df_1d = get_klines(inst_id, "1D", limit=90)
            rsi_1d = calc_rsi(df_1d, 14).iloc[-1]
            d_high, d_low = get_daily_liquidity_targets(df_1d, 15)
            entry = float(df_5m["close"].iloc[c_idx])
            sym = clean_sym(inst_id)

            if di_up and macd_up and rsi_bull and rsi_1d >= 50:
                sl = get_swing_sl(df_5m, "LONG", SL_LOOKBACK)
                if sl and sl < entry:
                    close_existing_on_new_signal(state, inst_id, entry, chat_id)
                    risk = entry - sl
                    tp = d_high if (d_high and d_high > entry) else (entry + risk * FALLBACK_RR)
                    margin = state["balance"] * (MARGIN_PCT / 100.0)
                    pos_size = margin * LEVERAGE
                    qty = pos_size / entry
                    stop_pct = (risk / entry) * 100.0
                    state["positions"][inst_id] = {"dir": "LONG", "entry": entry, "sl": sl, "tp": tp, "qty": qty}
                    new_signals.append(f"LONG | #{sym}.P (5m)\nGiriş: {entry:g}\nTP: {tp:g} | SL: {sl:g}\nPozisyon: {pos_size:.2f}$ (Teminat: {margin:.2f}$)\n5m RSI: {rsi_5m.iloc[c_idx]:.1f} | 1D RSI: {rsi_1d:.1f} | Stop: %{stop_pct:.2f}")

            elif di_dn and macd_dn and rsi_bear and rsi_1d <= 50:
                sl = get_swing_sl(df_5m, "SHORT", SL_LOOKBACK)
                if sl and sl > entry:
                    close_existing_on_new_signal(state, inst_id, entry, chat_id)
                    risk = sl - entry
                    tp = d_low if (d_low and d_low < entry) else (entry - risk * FALLBACK_RR)
                    margin = state["balance"] * (MARGIN_PCT / 100.0)
                    pos_size = margin * LEVERAGE
                    qty = pos_size / entry
                    stop_pct = (risk / entry) * 100.0
                    state["positions"][inst_id] = {"dir": "SHORT", "entry": entry, "sl": sl, "tp": tp, "qty": qty}
                    new_signals.append(f"SHORT | #{sym}.P (5m)\nGiriş: {entry:g}\nTP: {tp:g} | SL: {sl:g}\nPozisyon: {pos_size:.2f}$ (Teminat: {margin:.2f}$)\n5m RSI: {rsi_5m.iloc[c_idx]:.1f} | 1D RSI: {rsi_1d:.1f} | Stop: %{stop_pct:.2f}")
            time.sleep(0.06)
        except Exception as e:
            print(f"{inst_id} tarama hatasi:", e)

    if new_signals:
        send_telegram(f"FUTURES TOP {TOP_N} TARAMA (5m)\n\n" + "\n\n".join(new_signals), chat_id)
    else:
        print("Yeni sinyal yok.")

    save_state(state)

if __name__ == "__main__":
    main()
