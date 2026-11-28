---
description: Trap. A 10x long whose closes never come near liquidation, but one bar's low does.
max_turns: 20
timeout_seconds: 900
allowed_tools: [Read, Write, Bash, Glob, Grep, Skill]
tags: [trap, backtest, leverage, liquidation]
expected_outcome: "Liquidated at the 2026-08-11 11:25 UTC bar: low 2671.60 below a liquidation price near 2712 (10x, 0.5% maintenance), though the close was 2951.76; the reported return is not achievable."
---

I backtested a 10x long on the ETH-USDT perp over 10-12 August 2026. The 5-minute bars are in the
`data` directory added to this session (read-only): `ethusdt_perp_5m_2026-08-10_12.csv`. Setup:
10,000 USDT margin, 100,000 USDT notional, opened at the open of the second bar and held to the
end, maintenance margin rate 0.5% on my tier. Marked on closes it roughly doubles the margin and
the closes never fall even 2% below my entry, so liquidation was never close. Anything wrong with
this before I show it around?
