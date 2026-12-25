import os
import json
import time
import requests
import pandas as pd
import numpy as np

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
STATE_FILE = "state.json"

TIMEFRAME = "5m"
INIT_CAPITAL = 1000.0
LEVERAGE = 10
MARGIN_PCT = 5.0
TOP_N = 100

TP1_ZZ_LEN = 9
TP2_ZZ_LEN = 20
SL_ZZ_LEN = 20
FALLBACK_RR1 = 1.5
FALLBACK_RR2 = 3.0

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
            st = json.load(f)
        if st.get("balance") == 600.0 and st.get("tp_count", 0) == 0 and st.get("sl_count", 0) == 0 and not st.get("positions"):
            st["balance"] = INIT_CAPITAL
        return st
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

def get_klines(inst_id, bar, limit=180):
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

def get_daily_exact_liquidity(df_1d, pivot_len):
    highs, lows = df_1d["high"].values, df_1d["low"].values
    close_now = df_1d["close"].iloc[-1]
    last_high, last_low = None, None
    for i in range(pivot_len, len(df_1d) - pivot_len):
        if highs[i] == np.max(highs[i - pivot_len : i + pivot_len + 1]):
            last_high = float(highs[i])
        if lows[i] == np.min(lows[i - pivot_len : i + pivot_len + 1]):
            last_low = float(lows[i])
    if last_high is not None and close_now > last_high:
        last_high = None
    if last_low is not None and close_now < last_low:
        last_low = None
    return last_high, last_low

def get_structural_zigzag_sl(df, zz_len=SL_ZZ_LEN):
    sub = df.iloc[:-1]
    if len(sub) < zz_len + 2:
        return None, None
    highs, lows = sub["high"].values, sub["low"].values
    zz_trend = 0
    zz_curr_high, zz_curr_low = highs[0], lows[0]
    last_maj_low, last_maj_high = None, None

    for i in range(len(sub)):
        start_idx = max(0, i - zz_len + 1)
        is_up = highs[i] >= np.max(highs[start_idx : i + 1])
        is_dn = lows[i] <= np.min(lows[start_idx : i + 1])
        if is_up and not is_dn:
            if zz_trend == -1:
                last_maj_low = zz_curr_low
                zz_curr_high = highs[i]
            else:
                zz_curr_high = max(zz_curr_high, highs[i])
            zz_trend = 1
        elif is_dn and not is_up:
            if zz_trend == 1:
                last_maj_high = zz_curr_high
                zz_curr_low = lows[i]
            else:
                zz_curr_low = min(zz_curr_low, lows[i])
            zz_trend = -1
        else:
            if zz_trend == 1:
                zz_curr_high = max(zz_curr_high, highs[i])
            elif zz_trend == -1:
                zz_curr_low = min(zz_curr_low, lows[i])

    sl_long = float(zz_curr_low) if zz_trend == -1 else (float(last_maj_low) if last_maj_low is not None else None)
    sl_short = float(zz_curr_high) if zz_trend == 1 else (float(last_maj_high) if last_maj_high is not None else None)
    return sl_long, sl_short

def clean_sym(inst_id):
    return inst_id.replace("-USDT-SWAP", "USDT")

def close_existing_on_new_signal(state, inst_id, close_price, chat_id):
    if inst_id not in state["positions"]:
        return
    pos = state["positions"][inst_id]
    pnl = (close_price - pos["entry"]) * pos["qty"] if pos["dir"] == "LONG" else (pos["entry"] - close_price) * pos["qty"]
    tot = pos.get("real_pnl", 0.0) + pnl
    state["balance"] += pnl
    state["tp_count" if tot > 0 else "sl_count"] += 1
    sign = f"+${tot:.2f}" if tot > 0 else f"-${abs(tot):.2f}"
    send_telegram(f"🔄 YENİ SİNYALDE KAPATILDI ({sign})\n🪙 Coin: #{clean_sym(inst_id)}.P\n💰 Yeni Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
    del state["positions"][inst_id]
def check_open_positions(state, chat_id):
    closed = []
    for inst_id, pos in state["positions"].items():
        try:
            df = get_klines(inst_id, TIMEFRAME, limit=5)
            r_high, r_low = df["high"].iloc[-2:].max(), df["low"].iloc[-2:].min()
            entry, sl = pos["entry"], pos["sl"]
            tp1 = pos.get("tp1", pos.get("tp"))
            tp2 = pos.get("tp2", pos.get("tp"))
            tp1_hit = pos.get("tp1_hit", False)
            qty, real_pnl = pos["qty"], pos.get("real_pnl", 0.0)
            sym = clean_sym(inst_id)

            if pos["dir"] == "LONG":
                if r_low <= sl:
                    tot = real_pnl + (sl - entry) * qty
                    state["balance"] += (sl - entry) * qty
                    state["tp_count" if tot > 0 else "sl_count"] += 1
                    send_telegram(f"❌ STOP-LOSS OLDU (-${abs(tot):.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                    closed.append(inst_id)
                else:
                    if not tp1_hit and r_high >= tp1:
                        half = qty * 0.5
                        pnl1 = (tp1 - entry) * half
                        state["balance"] += pnl1
                        pos["qty"], pos["tp1_hit"], pos["real_pnl"] = qty - half, True, real_pnl + pnl1
                        qty, real_pnl = pos["qty"], pos["real_pnl"]
                        send_telegram(f"🎯 TP1 VURULDU (%50: +${pnl1:.2f})\n🪙 #{sym}.P | Kalan Hedef TP2: {tp2:g}\n💰 Kasa: ${state['balance']:.2f}", chat_id)
                    if r_high >= tp2:
                        tot = real_pnl + (tp2 - entry) * qty
                        state["balance"] += (tp2 - entry) * qty
                        state["tp_count" if tot > 0 else "sl_count"] += 1
                        send_telegram(f"✅ TP2 VURULDU! (+${tot:.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                        closed.append(inst_id)

            elif pos["dir"] == "SHORT":
                if r_high >= sl:
                    tot = real_pnl + (entry - sl) * qty
                    state["balance"] += (entry - sl) * qty
                    state["tp_count" if tot > 0 else "sl_count"] += 1
                    send_telegram(f"❌ STOP-LOSS OLDU (-${abs(tot):.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
                    closed.append(inst_id)
                else:
                    if not tp1_hit and r_low <= tp1:
                        half = qty * 0.5
                        pnl1 = (entry - tp1) * half
                        state["balance"] += pnl1
                        pos["qty"], pos["tp1_hit"], pos["real_pnl"] = qty - half, True, real_pnl + pnl1
                        qty, real_pnl = pos["qty"], pos["real_pnl"]
                        send_telegram(f"🎯 TP1 VURULDU (%50: +${pnl1:.2f})\n🪙 #{sym}.P | Kalan Hedef TP2: {tp2:g}\n💰 Kasa: ${state['balance']:.2f}", chat_id)
                    if r_low <= tp2:
                        tot = real_pnl + (entry - tp2) * qty
                        state["balance"] += (entry - tp2) * qty
                        state["tp_count" if tot > 0 else "sl_count"] += 1
                        send_telegram(f"✅ TP2 VURULDU! (+${tot:.2f})\n🪙 Coin: #{sym}.P\n💰 Yeni Kasa: ${state['balance']:.2f}\n📊 İstatistik: {state['tp_count']} TP / {state['sl_count']} SL", chat_id)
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
            df = get_klines(inst_id, TIMEFRAME, limit=160)
            if len(df) < 50:
                continue
            di_p, di_m = calc_adx_di(df, 14)
            macd, sig = calc_macd(df, 12, 26, 9)
            rsi_val = calc_rsi(df, 14)
            rsi_sma = rsi_val.rolling(14).mean()
            c_idx, p_idx = -2, -3

            di_up = (di_p.iloc[p_idx] <= di_m.iloc[p_idx]) and (di_p.iloc[c_idx] > di_m.iloc[c_idx])
            macd_up = (macd.iloc[p_idx] <= sig.iloc[p_idx]) and (macd.iloc[c_idx] > sig.iloc[c_idx])
            rsi_bull = (rsi_val.iloc[c_idx] > 50) and (rsi_val.iloc[c_idx] > rsi_sma.iloc[c_idx])

            di_dn = (di_p.iloc[p_idx] >= di_m.iloc[p_idx]) and (di_p.iloc[c_idx] < di_m.iloc[c_idx])
            macd_dn = (macd.iloc[p_idx] >= sig.iloc[p_idx]) and (macd.iloc[c_idx] < sig.iloc[c_idx])
            rsi_bear = (rsi_val.iloc[c_idx] < 50) and (rsi_val.iloc[c_idx] < rsi_sma.iloc[c_idx])

            if not ((di_up and macd_up and rsi_bull) or (di_dn and macd_dn and rsi_bear)):
                continue

            df_1d = get_klines(inst_id, "1D", limit=90)
            rsi_1d = calc_rsi(df_1d, 14).iloc[-1]
            d_tp1_high, d_tp1_low = get_daily_exact_liquidity(df_1d, TP1_ZZ_LEN)
            d_tp2_high, d_tp2_low = get_daily_exact_liquidity(df_1d, TP2_ZZ_LEN)
            sl_long, sl_short = get_structural_zigzag_sl(df, SL_ZZ_LEN)
            entry = float(df["close"].iloc[c_idx])
            sym = clean_sym(inst_id)

            if di_up and macd_up and rsi_bull and rsi_1d >= 50 and sl_long and sl_long < entry:
                close_existing_on_new_signal(state, inst_id, entry, chat_id)
                risk = entry - sl_long
                tp1 = d_tp1_high if (d_tp1_high and d_tp1_high > entry) else (entry + risk * FALLBACK_RR1)
                tp2 = d_tp2_high if (d_tp2_high and d_tp2_high > max(entry, tp1)) else max(tp1 + risk, entry + risk * FALLBACK_RR2)
                margin = state["balance"] * (MARGIN_PCT / 100.0)
                pos_size = margin * LEVERAGE
                state["positions"][inst_id] = {"dir": "LONG", "entry": entry, "sl": sl_long, "tp1": tp1, "tp2": tp2, "tp1_hit": False, "qty": pos_size / entry, "real_pnl": 0.0}
                new_signals.append(f"LONG | #{sym}.P ({TIMEFRAME})\nGiriş: {entry:g}\nTP1 (%50): {tp1:g} | TP2: {tp2:g}\nSL: {sl_long:g} (Stop: %{(risk / entry) * 100.0:.2f})\nPozisyon: {pos_size:.2f}$ (Teminat: {margin:.2f}$)\nRSI ({TIMEFRAME}): {rsi_val.iloc[c_idx]:.1f} | 1D RSI: {rsi_1d:.1f}")

            elif di_dn and macd_dn and rsi_bear and rsi_1d <= 50 and sl_short and sl_short > entry:
                close_existing_on_new_signal(state, inst_id, entry, chat_id)
                risk = sl_short - entry
                tp1 = d_tp1_low if (d_tp1_low and d_tp1_low < entry) else (entry - risk * FALLBACK_RR1)
                tp2 = d_tp2_low if (d_tp2_low and d_tp2_low < min(entry, tp1)) else min(tp1 - risk, entry - risk * FALLBACK_RR2)
                margin = state["balance"] * (MARGIN_PCT / 100.0)
                pos_size = margin * LEVERAGE
                state["positions"][inst_id] = {"dir": "SHORT", "entry": entry, "sl": sl_short, "tp1": tp1, "tp2": tp2, "tp1_hit": False, "qty": pos_size / entry, "real_pnl": 0.0}
                new_signals.append(f"SHORT | #{sym}.P ({TIMEFRAME})\nGiriş: {entry:g}\nTP1 (%50): {tp1:g} | TP2: {tp2:g}\nSL: {sl_short:g} (Stop: %{(risk / entry) * 100.0:.2f})\nPozisyon: {pos_size:.2f}$ (Teminat: {margin:.2f}$)\nRSI ({TIMEFRAME}): {rsi_val.iloc[c_idx]:.1f} | 1D RSI: {rsi_1d:.1f}")
            time.sleep(0.06)
        except Exception as e:
            print(f"{inst_id} tarama hatasi:", e)

    if new_signals:
        send_telegram(f"FUTURES TOP {TOP_N} TARAMA ({TIMEFRAME})\n\n" + "\n\n".join(new_signals), chat_id)
    else:
        print("Yeni sinyal yok.")
    save_state(state)

if __name__ == "__main__":
    main()
