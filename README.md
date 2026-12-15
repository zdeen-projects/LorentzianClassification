# Lorentzian Classification for NinjaTrader 8

A NinjaScript (C#) port of jdehorty's open-source TradingView indicator
[Machine Learning: Lorentzian Classification](https://www.tradingview.com/script/WhBzgfDu-Machine-Learning-Lorentzian-Classification/).

Original algorithm and Pine Script by **jdehorty**. NinjaScript port by **Zoheib Deen**, 2026.

## License
The original script is licensed under the Mozilla Public License 2.0, so this port is released under MPL 2.0 as well. See `LICENSE`. The original license notice and credit are kept in the source file header.

## What I did
- Translated the indicator from Pine Script to NinjaScript, including the feature engine, the Lorentzian-distance nearest-neighbor classifier, the kernel regression filter, and the entry and exit logic.
- Adapted it to NinjaTrader's bar-by-bar execution model and plotting.
- Added sound alerts for entry and exit signals.

## Differences from the original
- Entries are shown as arrows instead of labels.
- The trade-stats table is not included.
- Sound alerts replace TradingView's `alertcondition` alerts.

## Installation
1. Copy `LorentzianClassificationV4.cs` into `Documents/NinjaTrader 8/bin/Custom/Indicators/`.
2. Open the NinjaScript Editor in NinjaTrader 8 and compile (F5).
3. Add "LorentzianClassification" to a chart.

## Disclaimer
For educational purposes only. This is not financial advice, and past signals do not guarantee future results.
