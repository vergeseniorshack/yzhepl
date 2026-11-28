# Aperiodic catalog (snapshot)

Generated on 2026-11-24 from https://aperiodic.io/catalog.json (refresh: the same URL, or
`https://aperiodic.io/llms.txt`). Plan names are the catalog's own tier labels; prices live only
at https://aperiodic.io/pricing. Every metrics dataset is free with no key on the two preview
slices (BTC-USDT perp, Binance, 5m, May 2025; NVDA-USDT perp, Binance, 1h, July 2026).

Read this file when you need a dataset id or a field name. Conventions for every metrics dataset:
`time` is the bar open in UTC (left label; known at time + interval); exchanges are
`binance-futures`, `okx-perps`, `hyperliquid-perps`; 15s and 30s bars are Institutional only.

## Metrics datasets

| Dataset | Plan | Intervals | What it is |
|---|---|---|---|
| `flow` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Directional order flow split by taker buy vs. sell, broken into small/medium/large notional segments, with a flow toxicity score. |
| `trade_size` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Trade notional split into small (< $100), medium ($100–$1,000), and large (≥ $1,000) segments, with summary statistics for individual trade sizes. |
| `range` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Intrabar high-low price range and full distribution statistics (mean, median, std, skewness, kurtosis) for trade prices within each interval. |
| `impact` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | How much each unit of trading volume moves the price, measured via Amihud illiquidity, Kyle lambda, impact per notional, and large-trade reversal. |
| `updownticks` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Uptick and downtick count, volume, ratios and percentages based on price movement direction. |
| `run_structure` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Consecutive same-direction trade run lengths, imbalance, flip rate, and price change on direction flip. |
| `returns` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Log-return based metrics: variance, realized volatility, bipower variation, jump ratio, autocorrelation, and trendiness. |
| `slippage` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | How much each trade pays above the best ask (buys) or receives below the best bid (sells) relative to the prevailing quote, aggregated per interval. |
| `basis` | Pro | 1m, 5m, 15m, 30m, 1h, 4h, 1d | Perpetual futures mark price premium over index price (basis) and last trade price, in absolute and basis-point terms. |
| `funding` | Pro | 1m, 5m, 15m, 30m, 1h, 4h, 1d | Funding rate and update frequencies for perpetual futures contracts. |
| `open_interest` | Pro | 1m, 5m, 15m, 30m, 1h, 4h, 1d | Open interest values with percentage change, volatility, and OI/price change ratio. |
| `derivative_price` | Pro | 1m, 5m, 15m, 30m, 1h, 4h, 1d | Snapshot of mark, index, and last trade prices with interval percentage changes and pairwise divergence ratios. |
| `ohlcv` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Open, High, Low, Close, Volume candlestick data with notional volume. |
| `vtwap` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Volume-weighted and time-weighted average prices for precise execution benchmarks. |
| `l1_price` | Pro | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Best bid and ask prices with quantities, midprice, quantity-weighted midprice, time/volume-weighted averages, and quote update frequency. |
| `l1_imbalance` | Prime | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Bid/ask imbalance, ratio, percentages — both instantaneous (last) and averaged over the interval. |
| `l1_liquidity` | Prime | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Spread (absolute and bps), depth, dollar depth — instantaneous and interval-averaged. |
| `l2_imbalance` | Prime | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Multi-depth (5, 10, 20, 25 levels) order book imbalance, ratio, and averages. |
| `l2_liquidity` | Prime | 15s, 30s, 1m, 5m, 15m, 30m, 1h, 4h, 1d | Total bid/ask depth aggregated over 5, 10, 20, 25 order book levels — instantaneous and interval-averaged. |
| `flow_indices` | Prime | 15m, 30m, 1h, 4h, 1d | Two bounded reads of taker flow: conviction, the time-decayed share of recent bars one side won, and flow pressure, the net aggressor share of the bar. |
| `positioning` | Prime | 15m, 30m, 1h, 4h, 1d | Whether positions are building or unwinding beyond what price explains, how large open interest is against daily trading, and the funding paid on new positions. |

### `flow`: Flow Metrics

- `taker_buy_volume`: Total buy-side traded notional in the interval
- `taker_sell_volume`: Total sell-side traded notional in the interval
- `taker_buy_count`: Number of buy-side trades in the interval
- `taker_sell_count`: Number of sell-side trades in the interval
- `volume_delta`: Buy-side traded quantity minus sell-side traded quantity
- `volume_delta_notional`: Buy-side traded notional minus sell-side traded notional
- `flow_entropy`: Entropy of the buy-versus-sell notional split in the interval
- `flow_toxicity_score`: Past-normalized signed notional flow multiplied by past-normalized short-horizon realized volatility
- `taker_buy_sell_ratio`: Buy-side traded notional divided by sell-side traded notional
- `taker_buy_sell_count_ratio`: Buy-side trade count divided by sell-side trade count
- `taker_buy_sell_percentage`: Share of traded notional that came from buy-side trades
- `taker_buy_sell_count_percentage`: Share of trades that were buy-side trades
- `taker_buy_small_order_volume`: Total buy-side notional from small trades under $100
- `taker_buy_small_order_count`: Number of buy-side trades under $100
- `taker_buy_medium_order_volume`: Total buy-side notional from medium trades from $100 to under $1,000
- `taker_buy_medium_order_count`: Number of buy-side trades from $100 to under $1,000
- `taker_buy_large_order_volume`: Total buy-side notional from large trades of at least $1,000
- `taker_buy_large_order_count`: Number of buy-side trades of at least $1,000
- `taker_sell_small_order_volume`: Total sell-side notional from small trades under $100
- `taker_sell_small_order_count`: Number of sell-side trades under $100
- `taker_sell_medium_order_volume`: Total sell-side notional from medium trades from $100 to under $1,000
- `taker_sell_medium_order_count`: Number of sell-side trades from $100 to under $1,000
- `taker_sell_large_order_volume`: Total sell-side notional from large trades of at least $1,000
- `taker_sell_large_order_count`: Number of sell-side trades of at least $1,000
- `taker_buy_small_order_percentage`: Ratio of small buy-side trade notional to total buy-side traded notional
- `taker_buy_medium_order_percentage`: Ratio of medium buy-side trade notional to total buy-side traded notional
- `taker_buy_large_order_percentage`: Ratio of large buy-side trade notional to total buy-side traded notional
- `taker_buy_small_order_count_percentage`: Share of buy-side trades that were small trades
- `taker_buy_medium_order_count_percentage`: Share of buy-side trades that were medium trades
- `taker_buy_large_order_count_percentage`: Share of buy-side trades that were large trades
- `taker_sell_small_order_percentage`: Ratio of small sell-side trade notional to total sell-side traded notional
- `taker_sell_medium_order_percentage`: Ratio of medium sell-side trade notional to total sell-side traded notional
- `taker_sell_large_order_percentage`: Ratio of large sell-side trade notional to total sell-side traded notional
- `taker_sell_small_order_count_percentage`: Share of sell-side trades that were small trades
- `taker_sell_medium_order_count_percentage`: Share of sell-side trades that were medium trades
- `taker_sell_large_order_count_percentage`: Share of sell-side trades that were large trades

### `trade_size`: Trade Size

- `small_order_volume`: Total traded notional from small trades under $100
- `small_order_count`: Number of trades under $100
- `medium_order_volume`: Total traded notional from medium trades from $100 to under $1,000
- `medium_order_count`: Number of trades from $100 to under $1,000
- `large_order_volume`: Total traded notional from large trades of at least $1,000
- `large_order_count`: Number of trades of at least $1,000
- `volume`: Total traded notional in the interval
- `n_trades`: Number of trades in the interval
- `small_order_percentage`: Ratio of small-trade notional to total traded notional
- `medium_order_percentage`: Ratio of medium-trade notional to total traded notional
- `large_order_percentage`: Ratio of large-trade notional to total traded notional
- `small_order_count_percentage`: Share of trades that were small trades
- `medium_order_count_percentage`: Share of trades that were medium trades
- `large_order_count_percentage`: Share of trades that were large trades
- `trade_amount_mean`: Average trade notional
- `trade_amount_median`: Median trade notional
- `trade_amount_std`: Standard deviation of trade notional
- `trade_amount_variance`: Variance of trade notional
- `trade_amount_skewness`: Skewness of the trade-notional distribution
- `trade_amount_kurtosis`: Kurtosis of the trade-notional distribution
- `trade_amount_min`: Smallest trade notional in the interval
- `trade_amount_max`: Largest trade notional in the interval
- `trade_amount_range_ratio`: Largest trade notional divided by smallest trade notional
- `trade_amount_cv`: Coefficient of variation of trade notional

### `range`: Price Range & Distribution

- `range`: Highest trade price minus lowest trade price
- `range_bps`: High-low trade price range in basis points of the closing price
- `price_mean`: Average trade price in the interval
- `price_median`: Median trade price in the interval
- `price_std`: Standard deviation of trade prices in the interval
- `price_variance`: Variance of trade prices in the interval
- `price_skewness`: Skewness of the trade-price distribution
- `price_kurtosis`: Kurtosis of the trade-price distribution
- `price_range_ratio`: Highest trade price divided by lowest trade price
- `price_cv`: Coefficient of variation of trade price

### `impact`: Impact Metrics

- `amihud_like`: Absolute interval return divided by total traded notional
- `kyle_like_lambda`: Covariance of trade returns and signed trade size divided by signed-size variance
- `impact_per_notional`: Absolute interval return divided by absolute signed notional flow
- `large_trade_reversal`: Average five-trade-ahead return after trades in the top 10% by notional
- `directional_impact_asymmetry`: Average buy-trade price impact minus average sell-trade price impact

### `updownticks`: Up / Down Tick Metrics

- `uptick_count`: Number of trades priced above the previous trade
- `downtick_count`: Number of trades priced below the previous trade
- `unchanged_count`: Number of trades priced the same as the previous trade
- `uptick_volume`: Total traded quantity on upticks
- `downtick_volume`: Total traded quantity on downticks
- `unchanged_volume`: Total traded quantity on unchanged ticks
- `uptick_downtick_volume_ratio`: Uptick traded quantity divided by downtick traded quantity
- `uptick_downtick_count_ratio`: Uptick trade count divided by downtick trade count
- `uptick_count_percentage`: Share of trades that were upticks
- `downtick_count_percentage`: Share of trades that were downticks
- `unchanged_count_percentage`: Share of trades that were unchanged ticks
- `uptick_volume_percentage`: Share of traded quantity that occurred on upticks
- `downtick_volume_percentage`: Share of traded quantity that occurred on downticks
- `unchanged_volume_percentage`: Share of traded quantity that occurred on unchanged ticks

### `run_structure`: Trade Run Structure

- `buy_run_max_len`: Longest consecutive run of buy-side trades
- `sell_run_max_len`: Longest consecutive run of sell-side trades
- `buy_run_mean_len`: Average length of consecutive buy-side runs
- `sell_run_mean_len`: Average length of consecutive sell-side runs
- `run_imbalance`: Normalized difference between the longest buy run and longest sell run
- `flip_rate`: Share of trades whose side flipped versus the previous trade
- `price_change_on_flip`: Average absolute price change when trade direction flips

### `returns`: Returns & Volatility

- `logret_var`: Variance of log returns within the interval
- `realized_vol`: Square root of the sum of squared log returns in the interval
- `bipower_variation`: Jump-robust volatility estimate built from adjacent absolute log returns
- `jump_ratio`: Share of realized variance not explained by bipower variation
- `ret_autocorr_lag1`: Lag-one autocorrelation of log returns within the interval
- `trendiness`: Absolute net log return divided by total absolute log return

### `slippage`: Slippage

- `slippage_mean`: Average slippage in price units versus the prevailing quote
- `slippage_bps_mean`: Average slippage in basis points versus the prevailing quote
- `slippage_bps_std`: Standard deviation of slippage in basis points
- `slippage_bps_median`: Median slippage in basis points
- `slippage_bps_p95`: 95th percentile slippage in basis points
- `slippage_bps_vwap`: Trade-size-weighted average slippage in basis points
- `slippage_bps_buy_mean`: Average slippage in basis points for buy-side trades
- `slippage_bps_sell_mean`: Average slippage in basis points for sell-side trades
- `slippage_bps_buy_sell_ratio`: Buy-side average slippage divided by sell-side average slippage
- `slippage_bps_sell_buy_ratio`: Sell-side average slippage divided by buy-side average slippage

### `basis`: Basis

- `basis`: Last mark price minus index price in the interval
- `basis_bps`: Last mark-versus-index spread in basis points of the index price
- `mark_price_spread`: Last mark price minus last traded price in the interval
- `mark_price_spread_bps`: Last mark-versus-last-price spread in basis points of the last price
- `basis_mean`: Average mark price minus index price in the interval
- `basis_bps_std`: Standard deviation of the mark-versus-index spread in basis points
- `mark_price_spread_mean`: Average mark price minus last traded price in the interval
- `mark_price_spread_bps_std`: Standard deviation of the mark-versus-last-price spread in basis points

### `funding`: Funding

- `funding_rate`: Last funding rate observed in the interval
- `funding_rate_update_frequency`: Average number of funding-rate updates per second in the interval
- `funding_rate_avg_update_interval`: Average seconds between funding-rate updates in the interval

### `open_interest`: Open Interest

- `open_interest`: Last open interest value in the interval
- `open_interest_pct_change`: Percentage change in open interest from the first value to the last value in the interval
- `open_interest_volatility`: Standard deviation of tick-to-tick open-interest percentage changes in the interval
- `oi_price_change_ratio`: Open-interest return divided by mark-price return over the interval

### `derivative_price`: Derivative Price

- `last_price`: Last traded price observed in the interval
- `index_price`: Last index price observed in the interval
- `mark_price`: Last mark price observed in the interval
- `last_price_pct_change`: Percentage change from the first last price to the final last price in the interval
- `index_price_pct_change`: Percentage change from the first index price to the final index price in the interval
- `mark_price_pct_change`: Percentage change from the first mark price to the final mark price in the interval
- `mark_index_pct_change_ratio`: Mark-price return divided by index-price return over the interval
- `mark_last_pct_change_ratio`: Mark-price return divided by last-price return over the interval
- `index_last_pct_change_ratio`: Index-price return divided by last-price return over the interval

### `ohlcv`: Candlesticks

- `open`: First trade price in the interval
- `high`: Highest trade price in the interval
- `low`: Lowest trade price in the interval
- `close`: Last trade price in the interval
- `volume`: Total traded quantity in the interval
- `volume_notional`: Total traded notional in the interval

### `vtwap`: VWAP / TWAP

- `vwap`: Trade-size-weighted average price in the interval
- `twap`: Arithmetic average trade price in the interval

### `l1_price`: L1 Price

- `ask_price`: Last best ask price in the interval
- `bid_price`: Last best bid price in the interval
- `ask_amount`: Last best ask quantity in the interval
- `bid_amount`: Last best bid quantity in the interval
- `quote_update_frequency`: Number of top-of-book quote updates in the interval
- `avg_update_interval`: Average milliseconds between top-of-book quote updates
- `midprice`: Midpoint between the last best bid and ask prices
- `weighted_midprice`: Midprice weighted by the opposite-side top-of-book quantity
- `bid_price_twap`: Average best bid price in the interval
- `ask_price_twap`: Average best ask price in the interval
- `bid_price_vwap`: Bid-price average weighted by best bid quantity
- `ask_price_vwap`: Ask-price average weighted by best ask quantity

### `l1_imbalance`: L1 Imbalance

- `imbalance`: Last best-bid quantity minus best-ask quantity in the interval
- `imbalance_ratio`: Last normalized difference between best-bid and best-ask quantity
- `bid_ask_ratio`: Last best-bid quantity divided by best-ask quantity
- `bid_percentage`: Last share of top-of-book quantity resting on the bid side
- `ask_percentage`: Last share of top-of-book quantity resting on the ask side
- `imbalance_avg`: Average best-bid quantity minus best-ask quantity in the interval
- `imbalance_ratio_avg`: Average normalized bid-ask quantity imbalance in the interval
- `bid_ask_ratio_avg`: Average best-bid quantity divided by best-ask quantity in the interval
- `bid_percentage_avg`: Average share of top-of-book quantity on the bid side
- `ask_percentage_avg`: Average share of top-of-book quantity on the ask side

### `l1_liquidity`: L1 Liquidity

- `spread`: Last best ask price minus best bid price in the interval
- `spread_bps`: Last bid-ask spread in basis points of the midprice
- `spread_depth_ratio`: Last bid-ask spread divided by total top-of-book quantity
- `total_depth`: Last total top-of-book quantity across bid and ask
- `dollar_depth_bid`: Last bid-side top-of-book notional
- `dollar_depth_ask`: Last ask-side top-of-book notional
- `total_dollar_depth`: Last total top-of-book notional across bid and ask
- `spread_avg`: Average bid-ask spread in the interval
- `spread_bps_avg`: Average bid-ask spread in basis points over the interval
- `spread_depth_ratio_avg`: Average spread-to-depth ratio over the interval
- `total_depth_avg`: Average total top-of-book quantity across bid and ask in the interval
- `dollar_depth_bid_avg`: Average bid-side top-of-book notional in the interval
- `dollar_depth_ask_avg`: Average ask-side top-of-book notional in the interval
- `total_dollar_depth_avg`: Average total top-of-book notional across bid and ask in the interval

### `l2_imbalance`: L2 Order Book Imbalance

- `imbalance_5`: Last top-5 bid quantity minus top-5 ask quantity
- `imbalance_10`: Last top-10 bid quantity minus top-10 ask quantity
- `imbalance_20`: Last top-20 bid quantity minus top-20 ask quantity
- `imbalance_25`: Last top-25 bid quantity minus top-25 ask quantity
- `imbalance_ratio_5`: Last normalized difference between top-5 bid and ask quantity
- `imbalance_ratio_10`: Last normalized difference between top-10 bid and ask quantity
- `imbalance_ratio_20`: Last normalized difference between top-20 bid and ask quantity
- `imbalance_ratio_25`: Last normalized difference between top-25 bid and ask quantity
- `bid_ask_ratio_5`: Last top-5 bid quantity divided by top-5 ask quantity
- `bid_ask_ratio_10`: Last top-10 bid quantity divided by top-10 ask quantity
- `bid_ask_ratio_20`: Last top-20 bid quantity divided by top-20 ask quantity
- `bid_ask_ratio_25`: Last top-25 bid quantity divided by top-25 ask quantity
- `imbalance_5_avg`: Average top-5 bid quantity minus top-5 ask quantity in the interval
- `imbalance_10_avg`: Average top-10 bid quantity minus top-10 ask quantity in the interval
- `imbalance_20_avg`: Average top-20 bid quantity minus top-20 ask quantity in the interval
- `imbalance_25_avg`: Average top-25 bid quantity minus top-25 ask quantity in the interval
- `imbalance_ratio_5_avg`: Average normalized difference between top-5 bid and ask quantity in the interval
- `imbalance_ratio_10_avg`: Average normalized difference between top-10 bid and ask quantity in the interval
- `imbalance_ratio_20_avg`: Average normalized difference between top-20 bid and ask quantity in the interval
- `imbalance_ratio_25_avg`: Average normalized difference between top-25 bid and ask quantity in the interval
- `bid_ask_ratio_5_avg`: Average top-5 bid quantity divided by top-5 ask quantity in the interval
- `bid_ask_ratio_10_avg`: Average top-10 bid quantity divided by top-10 ask quantity in the interval
- `bid_ask_ratio_20_avg`: Average top-20 bid quantity divided by top-20 ask quantity in the interval
- `bid_ask_ratio_25_avg`: Average top-25 bid quantity divided by top-25 ask quantity in the interval

### `l2_liquidity`: L2 Order Book Liquidity

- `ask_agg_5`: Last total ask quantity across the top 5 levels
- `ask_agg_10`: Last total ask quantity across the top 10 levels
- `ask_agg_20`: Last total ask quantity across the top 20 levels
- `ask_agg_25`: Last total ask quantity across the top 25 levels
- `bid_agg_5`: Last total bid quantity across the top 5 levels
- `bid_agg_10`: Last total bid quantity across the top 10 levels
- `bid_agg_20`: Last total bid quantity across the top 20 levels
- `bid_agg_25`: Last total bid quantity across the top 25 levels
- `ask_agg_5_avg`: Average total ask quantity across the top 5 levels in the interval
- `ask_agg_10_avg`: Average total ask quantity across the top 10 levels in the interval
- `ask_agg_20_avg`: Average total ask quantity across the top 20 levels in the interval
- `ask_agg_25_avg`: Average total ask quantity across the top 25 levels in the interval
- `bid_agg_5_avg`: Average total bid quantity across the top 5 levels in the interval
- `bid_agg_10_avg`: Average total bid quantity across the top 10 levels in the interval
- `bid_agg_20_avg`: Average total bid quantity across the top 20 levels in the interval
- `bid_agg_25_avg`: Average total bid quantity across the top 25 levels in the interval

### `flow_indices`: Flow Indices

- `conviction`: Time-decayed mean, with a 6-hour decay through the current bar, of the sign of taker buy minus taker sell notional, from −1 to 1. +1 when buyers won every recent bar, −1 when sellers did; NULL until 10 earlier bars, the first a week or more back
- `flow_pressure`: 100 × (taker buy − taker sell) ÷ (taker buy + taker sell) notional in the bar, from −100 (every taker sold) to 100 (every taker bought)

### `positioning`: Positioning

- `open_interest_divergence`: The open interest build (log open interest in contracts minus its 12-hour time-decayed mean, in units of that gap's 7-day root mean square, both over the bars before) left after removing what the same build on mark price explains (a 7-day time-decayed beta, both clipped at ±3), in units of its own 7-day root mean square. Positions building (above 0) or unwinding (below 0) beyond what price explains; uncorrelated with price
- `leverage_index`: Open interest notional divided by the 7-day time-decayed mean of daily taker notional, over the days before the bar's day. Open interest per dollar a day trades
- `crowding`: 1e4 × 1-day time-decayed funding rate × max(0, 100 × (log open interest − its 3.5-day time-decayed mean)). Funding, in bps per venue funding period, paid on positions being added; 0 while positions shrink


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
