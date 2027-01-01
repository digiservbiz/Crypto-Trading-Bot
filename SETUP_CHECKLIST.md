# Setup Checklist — Crypto Trading Bot

Work through these steps in order. Come back to this file and tick off each item as you complete it.

---

## Step 1 — Telegram (5 min)

- [ ] Go to `@BotFather` on Telegram
- [ ] Send `/mybots` → select your bot → **API Token** → copy new token
- [ ] Go to `@userinfobot` on Telegram → press Start → copy your chat ID
- [ ] Open `config.yaml` → fill in:
  ```yaml
  telegram:
    token: 'PASTE_TOKEN_HERE'
    chat_id: 'PASTE_CHAT_ID_HERE'
  ```
- [ ] Test it works:
  ```bash
  python -c "
  import requests
  token = 'YOUR_TOKEN'
  chat_id = 'YOUR_CHAT_ID'
  r = requests.post(f'https://api.telegram.org/bot{token}/sendMessage',
      json={'chat_id': chat_id, 'text': 'Bot is connected!'})
  print(r.json())
  "
  ```
  You should receive the message in Telegram.

---

## Step 2 — Binance Testnet (10 min)

- [ ] Go to **testnet.binance.vision** in your browser
- [ ] Click **Log In with GitHub** → authorize
- [ ] Click **Generate HMAC_SHA256 Key** → give it a label e.g. `crypto-bot`
- [ ] Copy the **API Key** and **Secret Key** (secret shown only once!)
- [ ] Open `config.yaml` → fill in:
  ```yaml
  exchange:
    name: 'binance'
    api_key: 'PASTE_API_KEY_HERE'
    api_secret: 'PASTE_SECRET_HERE'
    testnet: true       # KEEP THIS TRUE — uses fake money
  ```

---

## Step 3 — Get a VPS

- [ ] Sign up at **hetzner.com** → Cloud → create server
- [ ] Choose **CX22** (2 CPU, 4GB RAM) — €4/month
- [ ] Choose **Ubuntu 22.04**
- [ ] Add your SSH key or save the root password
- [ ] Note your server IP address

> Alternatives if Hetzner not available: DigitalOcean ($6/month), Vultr ($6/month)

---

## Step 4 — VPS Initial Setup

SSH into your VPS then run:

```bash
# Update system
apt update && apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com | sh
systemctl enable docker

# Install Python & Git
apt install -y python3 python3-pip git

# Clone the repo
git clone https://github.com/digiservbiz/Crypto-Trading-Bot.git
cd Crypto-Trading-Bot

# Install Python dependencies
pip3 install -r requirements.txt
```

- [ ] VPS is running and accessible via SSH
- [ ] Docker installed
- [ ] Repo cloned
- [ ] Dependencies installed (`pip install -r requirements.txt`)

---

## Step 5 — Configure the Bot on VPS

- [ ] Copy your filled-in `config.yaml` to the VPS (or edit it directly):
  ```bash
  nano config.yaml
  ```
  Make sure these are filled in:
  - `exchange.api_key` and `exchange.api_secret`
  - `exchange.testnet: true`
  - `telegram.token` and `telegram.chat_id`

- [ ] Enable the circuit breaker (add to `config.yaml`):
  ```yaml
  risk:
    max_daily_loss_pct: 3.0
    max_drawdown_pct: 10.0
  ```

---

## Step 6 — Download Training Data (20-40 min)

```bash
python -m scripts.download_data
```

- [ ] `data/BTC_USDT.csv` created
- [ ] `data/ETH_USDT.csv` created

---

## Step 7 — Train the Models

Run in this exact order:

```bash
python scripts/train.py garch        # ~30 seconds
python scripts/train.py anomaly      # ~5 minutes
python scripts/train.py sequential   # ~20-60 minutes
```

- [ ] GARCH model trained
- [ ] Anomaly model trained
- [ ] Sequential (LSTM/Transformer) model trained

---

## Step 8 — Run a Backtest

```bash
python scripts/backtest.py --config config.yaml --symbol BTC/USDT
```

- [ ] Backtest runs without errors
- [ ] Sharpe ratio > 1.0
- [ ] Win rate > 50%
- [ ] Max drawdown < 15%

If all 4 pass → models are good, proceed to Step 9.

---

## Step 9 — Start the Bot

```bash
docker-compose up -d
```

- [ ] Bot starts without errors (`docker-compose logs -f bot`)
- [ ] Telegram message received confirming bot started
- [ ] Streamlit dashboard accessible at `http://YOUR_VPS_IP:8501`
- [ ] Grafana monitoring at `http://YOUR_VPS_IP:3000`

---

## Step 10 — Observe on Testnet (1-2 weeks)

Watch the bot trade with fake money and verify everything works correctly.

- [ ] Bot runs 24h without crashing
- [ ] Telegram alerts arriving for every trade
- [ ] Signals look sensible (not trading randomly)
- [ ] Win rate > 50% over 1 week
- [ ] No stuck open positions
- [ ] Circuit breaker tested (optional)

---

## Step 11 — Go Live (real money)

Only do this after Step 10 is fully complete.

- [ ] Create a REAL Binance account at **binance.com**
- [ ] Enable 2FA on the Binance account
- [ ] Generate real API keys (with trading permissions only, no withdrawal)
- [ ] Update `config.yaml`:
  ```yaml
  exchange:
    api_key: 'REAL_API_KEY'
    api_secret: 'REAL_SECRET'
    testnet: false      # ← change this only now
  ```
- [ ] Start with a small amount (e.g. $100-200 USDT)
- [ ] Restart: `docker-compose down && docker-compose up -d`

---

## Optional Features to Enable (after bot is stable)

Enable one at a time, observe for a few days between each:

- [ ] Fear & Greed signal: set `signals.fear_greed_weight: 0.1` in config.yaml
- [ ] Funding rate signal: set `signals.funding_rate_weight: 0.1`
- [ ] Train regime detector: `python scripts/train.py regime`
- [ ] Google Trends signal: set `signals.google_trends_weight: 0.05`
- [ ] On-Chain data: get free Glassnode API key → add to `signals.glassnode_api_key`
- [ ] Auto-retraining: set `training.auto_retrain_threshold: 0.45`
- [ ] RL Agent: `python scripts/train.py rl` then set `models.rl_enabled: true`
- [ ] TWAP execution: set `execution.twap_enabled: true` (only for orders > $1000)
- [ ] Arbitrage scanner: add 2nd exchange to `arbitrage.exchanges`

---

## Emergency Commands

```bash
# Stop the bot immediately
docker-compose down

# View live logs
docker-compose logs -f bot

# Restart the bot
docker-compose restart bot

# Check if bot is running
docker-compose ps
```

---

*Last updated: 2027-01-01*
