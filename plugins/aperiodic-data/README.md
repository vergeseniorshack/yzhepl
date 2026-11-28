# aperiodic-data

```
/plugin marketplace add aperiodic-io/quant-skills
/plugin install aperiodic-data@quant-skills
```

An optional connector to Aperiodic's point-in-time market data for crypto and real-world-asset
perpetuals on Binance, OKX and Hyperliquid: order flow, top of book and order book metrics,
funding, basis, open interest and mark/index prices, as Parquet. This plugin is published by
Aperiodic, the company that sells the data. Nothing else in this repository needs it: every other
skill runs on your own files.

What it adds:

- the `aperiodic-data` skill, which tells the agent how to fetch the data and what the columns mean
  (bars are labelled by their open, some columns arrive as float32, funding is the running
  estimate), and maps it to the repository's column names;
- Aperiodic's hosted MCP server (`https://aperiodic.io/mcp`, in `.mcp.json`). It needs no key for
  the free slices; for anything else, sign in when your client asks, or send your own key in an
  `X-API-KEY` header. No key is stored in this plugin.

Free with no key or signup: every metrics dataset on the BTC-USDT perp (Binance, 5-minute bars, May
2025) and on the NVDA-USDT perp (Binance, hourly bars, July 2026). A free account adds Q3 2026 on BTC,
ETH, SOL and ten RWA perps at hourly to daily bars. Plans: https://aperiodic.io/pricing.

Nothing is sent anywhere unless you ask the agent to fetch data. No telemetry.

Privacy: https://aperiodic.io/privacy-policy
