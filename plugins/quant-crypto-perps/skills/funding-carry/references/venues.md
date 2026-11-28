# Venue funding rules (read 2026-11-24, re-read 2026-11-26)

Venues change these rules, often without notice (Binance says it makes cap- and floor-triggered
interval changes "without announcement"). Before you rely on any line below for a result, open the
source link, check that it still says the same thing, and give the date you read it in the report.
If it has changed, say so and use the venue's current text.

## Binance USDⓈ-M perpetuals

Source: "Introduction to Binance Futures Funding Rates",
https://www.binance.com/en/support/faq/introduction-to-binance-futures-funding-rates-360033525031
(read 2026-11-24, re-read 2026-11-26). API: https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History
and .../Get-Funding-Rate-Info (read 2026-11-24, re-read 2026-11-26).

- Rate = [average premium index + clamp(interest - premium, -0.05%, +0.05%)] / (8 / N), N = the
  settlement interval in hours. So a 4h contract's quoted rate is already per 4 hours and a 1h
  contract's per hour.
- Interest 0.03% a day (0.01% per 8h) by default; some contracts (ETHBTC) use 0%. The stock perps
  (e.g. NVDAUSDT) settled at exactly 0 in 75% of settlements in July 2026 (Binance's archive),
  which fits a 0% interest component with the clamp absorbing any premium within +-0.05%: an
  inference from the data, not a documented rule.
- Premium index sampled every 5 seconds; averaged with later samples weighted more for intervals
  over 1 hour, equally for 1-hour intervals.
- Default settlements 00:00, 08:00, 16:00 UTC (8h); the page allows "a 15-second deviation in the
  actual funding fee transaction time".
  Many contracts are on 4h permanently (in 2025-26 the archive shows 4h for HYPEUSDT, TRUMPUSDT,
  ENAUSDT, WIFUSDT and others).
- Cap and floor: +-0.75 x the maintenance margin ratio for the symbols the page lists (BTCUSDT,
  ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT and others), +-2% for every other USDⓈ-M perpetual. Binance
  may change them in extreme volatility, "capped at -1 for floor and 1 for cap" (no unit given).
  `fundingInfo` shows a symbol's adjusted cap and floor.
- From 2025-05-02 08:00 UTC: if a settlement hits the cap or floor, the interval moves from 8h or
  4h to 1h, starting at the next hour.
- From 2026-01-02 12:00 UTC: after 16 consecutive 1h cycles with |rate| <= 0.025%, it moves back to
  4h on the 17th.
- Positive rate: longs pay shorts. Negative: shorts pay longs.
- Payment = position size x **mark price** x rate. Binance takes no fee on funding.
- Where the interval of each settlement is recorded:
  - the public archive, one CSV per symbol and month, with `calc_time`, `funding_interval_hours`,
    `last_funding_rate`:
    `https://data.binance.vision/data/futures/um/monthly/fundingRate/<SYMBOL>/<SYMBOL>-fundingRate-<YYYY-MM>.zip`
    (daily files under `.../daily/fundingRate/`). Best source for history; it validates a rebuild.
  - `GET /fapi/v1/fundingRate` returns `fundingTime` (ms), `fundingRate`, `markPrice`, `rateType`
    and **no interval**: infer it from the gap between settlements (carry.py does). At most 1000
    rows a call (default 100; the latest 200 without start and end times): page through a month
    of 1h settlements.
  - `GET /fapi/v1/fundingInfo` lists `fundingIntervalHours` only for symbols that have had a cap,
    floor or interval adjustment, and only the current value.
- `rateType` is `Regular` or `Special`; `Special` is an extra rate from stock dividends on stock
  perps. Report it apart from carry.
- `fapi.binance.com` answers HTTP 451 from some regions (US egress included); the archive host
  data.binance.vision answered from the same machine on 2026-11-24.

## Hyperliquid

Source: Hyperliquid docs, "Funding", https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding;
API: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint/perpetuals
(both read 2026-11-24; the Funding page and the API answers re-read 2026-11-26).

- Paid every hour. The rate is computed as an 8-hour rate and one eighth of it is paid each hour.
- Rate = average premium index + clamp(interest - premium, -0.05%, +0.05%); interest 0.01% per 8h,
  i.e. 0.00125% per hour. The page calls that "11.6% APR": hourly compounding. Simple, as this
  skill annualises, it is 10.95%.
- Capped at 0.5% per hour; "the funding cap and funding interval do not depend on the asset"
  (Funding page, re-read 2026-11-26). Premium sampled every 5 seconds and averaged over the hour.
- Positive rate: longs pay shorts.
- Payment = position size x **oracle price** x rate (not mark).
- The API reports the hourly rate actually paid: `predictedFundings` lists `HlPerp` with
  `fundingIntervalHours` 1 next to `BinPerp` with 8 for the same coin. An interest-only hour in
  `fundingHistory` (`coin`, `fundingRate`, `premium`, `time` in ms) reads 0.0000125 (BTC, every
  hour of 2025-11-01, re-read 2026-11-26).
- HIP-3 markets (builder-deployed, including stock and FX perps) use a different premium formula
  (impact mid over oracle, minus 1) with a funding multiplier and interest rate set by the
  deployer: do not assume the formula above for them.

## OKX perpetual swaps

Source: OKX help centre, "Perpetual funding fee mechanism",
https://www.okx.com/help/perps-funding-fee-mechanism (read 2026-11-24; re-read 2026-11-26, page
updated 2026-10-28).

- Default every 8 hours (00:00, 08:00, 16:00 UTC); some contracts settle every 1, 2 or 4 hours.
- Rate = clamp[(average premium + clamp(interest - average premium, -0.05%, +0.05%)) / (8 / N),
  floor, cap]; interest 0.01%, fixed across settlement intervals.
- When a settlement hits the cap or floor, the frequency escalates one level (8h -> 4h -> 2h -> 1h).
  It reverts to the contract default if the rate stayed within +-0.20% over the preceding 12
  hours, checked only at default settlement times. These frequency changes do not apply to OKX's
  traditional-asset perps (equities, ETFs, commodities).
- Positive rate: longs pay shorts.
- Payment = position value x rate, position value at **mark price** (USDT/USDC-margined:
  contracts x contract size x multiplier x mark). Coin-margined contracts divide by mark instead.
- OKX's funding-rate history API (v5 `GET /api/v5/public/funding-rate-history`, docs at
  https://www.okx.com/docs-v5/en/, read 2026-11-26) returns `fundingTime` (ms, as a string),
  `fundingRate` ("Predicted funding rate"), `realizedRate` ("Actual funding rate"), `method` and
  `formulaType`, newest first. Use `realizedRate`; `carry.py` reads it first when both are present.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
