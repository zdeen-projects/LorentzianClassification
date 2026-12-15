#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using System.Xml.Serialization;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Chart;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// © jdehorty, original Pine Script: Machine Learning: Lorentzian Classification
// Ported to NinjaScript (C#) by Zoheib Deen, 2026

public enum LcPriceSource { Close, Open, High, Low, HL2, HLC3, OHLC4, HLCC4 }
public enum LcFeatureType { RSI, WT, CCI, ADX }
public enum LcBarColorScheme { Default, Solid }

namespace NinjaTrader.NinjaScript.Indicators
{
    public class LorentzianClassification : Indicator
    {
        private const int Horizon = 4;

        private List<double>[] features;
        private List<int> labels;
        private List<double> distances;
        private List<int> predictions;
        private readonly double[] current = new double[5];

        private FeatureSlot[] slots;
        private PineMa emaFilter, atrHistorical, regimeAverage;
        private PineDmi adxFilter;

        private Series<double> source, ohlc4Series, trueRange;
        private Series<double> predictionSeries, yhat1Series, yhat2Series;
        private Series<double> regimeValue1, regimeValue2, regimeKlmf, regimeSlope;
        private Series<int> signalSeries, barsHeldSeries;
        private Series<int> lastStartLong, lastStartShort, lastAlertBullish, lastAlertBearish;
        private Series<bool> startLongSeries, startShortSeries, validLongExit, validShortExit;
        private Series<bool> emaUp, emaDown, smaUp, smaDown;

        private static readonly Color Teal = Color.FromRgb(0x00, 0x99, 0x88);
        private static readonly Color Red = Color.FromRgb(0xCC, 0x33, 0x11);
        private static readonly Color Gray = Color.FromRgb(0x78, 0x7B, 0x86);

        private Brush[] tealLadder, redLadder, solidGreen, solidRed;
        private Brush tealFull, redFull, neutralBrush, exitTeal, exitRed;
        private Brush barTeal, barRed, barGray, lineGreen, lineRed;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Lorentzian Classification";
                Name = "LorentzianClassification";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                DisplayInDataBox = true;
                DrawOnPricePanel = true;
                PaintPriceMarkers = true;
                ScaleJustification = NinjaTrader.Gui.Chart.ScaleJustification.Right;
                IsSuspendedWhileInactive = false;

                PriceSource = LcPriceSource.Close;
                NeighborsCount = 8;
                MaxBarsBack = 2000;
                ColorCompression = 1;
                ShowExits = false;
                UseDynamicExits = false;
                IncludeFullHistory = false;

                FeatureCount = 5;
                F1Type = LcFeatureType.RSI; F1ParamA = 14; F1ParamB = 1;
                F2Type = LcFeatureType.WT; F2ParamA = 10; F2ParamB = 11;
                F3Type = LcFeatureType.CCI; F3ParamA = 20; F3ParamB = 1;
                F4Type = LcFeatureType.ADX; F4ParamA = 20; F4ParamB = 2;
                F5Type = LcFeatureType.RSI; F5ParamA = 9; F5ParamB = 1;

                UseVolatilityFilter = true;
                UseRegimeFilter = true;
                RegimeThreshold = -0.1;
                UseAdxFilter = false;
                AdxThreshold = 20;
                UseEmaFilter = false;
                EmaPeriod = 200;
                UseSmaFilter = false;
                SmaPeriod = 200;

                UseKernelFilter = true;
                ShowKernelEstimate = true;
                UseKernelSmoothing = false;
                KernelLookback = 8;
                KernelRelativeWeight = 8.0;
                KernelRegressionLevel = 25;
                KernelLag = 2;

                ShowBarColors = true;
                ShowBarPredictions = true;
                UseAtrOffset = true;
                BarPredictionsOffset = 0;
                UseConfidenceGradient = true;
                BarColorScheme = LcBarColorScheme.Default;
                MaxLabels = 500;

                EnableSoundAlerts = true;
                BuySoundFile = NinjaTrader.Core.Globals.InstallDir + @"\sounds\Alert2.wav";
                SellSoundFile = NinjaTrader.Core.Globals.InstallDir + @"\sounds\Alert1.wav";
                ExitSoundFile = NinjaTrader.Core.Globals.InstallDir + @"\sounds\Alert4.wav";

                AddPlot(new Stroke(Brushes.DodgerBlue, 2), PlotStyle.Line, "KernelEstimate");
            }
            else if (State == State.DataLoaded)
            {
                features = new List<double>[5];
                for (int i = 0; i < 5; i++)
                    features[i] = new List<double>();
                labels = new List<int>();
                distances = new List<double>();
                predictions = new List<int>();

                source = NewSeries();
                ohlc4Series = NewSeries();
                trueRange = NewSeries();
                predictionSeries = NewSeries();
                yhat1Series = NewSeries();
                yhat2Series = NewSeries();
                regimeValue1 = NewSeries();
                regimeValue2 = NewSeries();
                regimeKlmf = NewSeries();
                regimeSlope = NewSeries();

                signalSeries = new Series<int>(this, MaximumBarsLookBack.Infinite);
                barsHeldSeries = new Series<int>(this, MaximumBarsLookBack.Infinite);
                lastStartLong = new Series<int>(this, MaximumBarsLookBack.Infinite);
                lastStartShort = new Series<int>(this, MaximumBarsLookBack.Infinite);
                lastAlertBullish = new Series<int>(this, MaximumBarsLookBack.Infinite);
                lastAlertBearish = new Series<int>(this, MaximumBarsLookBack.Infinite);

                startLongSeries = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                startShortSeries = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                validLongExit = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                validShortExit = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                emaUp = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                emaDown = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                smaUp = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                smaDown = new Series<bool>(this, MaximumBarsLookBack.Infinite);

                emaFilter = new PineMa(this, EmaPeriod, false);
                atrHistorical = new PineMa(this, 10, true);
                regimeAverage = new PineMa(this, 200, false);
                adxFilter = new PineDmi(this, 14);

                slots = new FeatureSlot[5];
                slots[0] = new FeatureSlot(this, F1Type, F1ParamA, F1ParamB);
                slots[1] = new FeatureSlot(this, F2Type, F2ParamA, F2ParamB);
                slots[2] = new FeatureSlot(this, F3Type, F3ParamA, F3ParamB);
                slots[3] = new FeatureSlot(this, F4Type, F4ParamA, F4ParamB);
                slots[4] = new FeatureSlot(this, F5Type, F5ParamA, F5ParamB);

                BuildBrushes();
            }
        }

        private Series<double> NewSeries()
        {
            return new Series<double>(this, MaximumBarsLookBack.Infinite);
        }

        protected override void OnBarUpdate()
        {
            if (BarsInProgress != 0)
                return;

            int bar = CurrentBar;

            //settings.source
            source[0] = ReadSource();
            ohlc4Series[0] = (Open[0] + High[0] + Low[0] + Close[0]) / 4.0;

            //ta.tr
            trueRange[0] = bar > 0
                ? Math.Max(High[0] - Low[0], Math.Max(Math.Abs(High[0] - Close[1]), Math.Abs(Low[0] - Close[1])))
                : High[0] - Low[0];

            //FeatureSeries
            for (int f = 0; f < 5; f++)
            {
                current[f] = slots[f].Compute();
                features[f].Add(current[f]);
            }

            //y_train_series
            double srcNow = source[0];
            double srcThen = bar >= Horizon ? source[Horizon] : double.NaN;
            labels.Add(srcThen < srcNow ? -1 : (srcThen > srcNow ? 1 : 0));

            //maxBarsBackIndex
            int lastBarIndex = State == State.Realtime ? bar : Bars.Count - 1;
            int maxBarsBackIndex = lastBarIndex >= MaxBarsBack ? lastBarIndex - MaxBarsBack : 0;

            //prediction
            double prediction = 0;
            if (bar >= maxBarsBackIndex)
            {
                double lastDistance = -1.0;
                int size = Math.Min(MaxBarsBack - 1, labels.Count - 1);
                int sizeLoop = Math.Min(MaxBarsBack - 1, size);
                int startIndex = IncludeFullHistory ? 0 : maxBarsBackIndex;
                int step = startIndex <= sizeLoop ? 1 : -1;
                int cut = (int)Math.Floor(NeighborsCount * 3.0 / 4.0 + 0.5);

                for (int i = startIndex; step > 0 ? i <= sizeLoop : i >= sizeLoop; i += step)
                {
                    if (i % 4 == 0)
                        continue;

                    double d = LorentzianDistance(i);
                    if (d >= lastDistance)
                    {
                        lastDistance = d;
                        distances.Add(d);
                        predictions.Add(labels[i]);
                        if (predictions.Count > NeighborsCount)
                        {
                            lastDistance = distances[cut];
                            distances.RemoveAt(0);
                            predictions.RemoveAt(0);
                        }
                    }
                }

                prediction = 0;
                for (int i = 0; i < predictions.Count; i++)
                    prediction += predictions[i];
            }
            predictionSeries[0] = prediction;

            //filter_volatility
            double historicalAtr = atrHistorical.Update(trueRange);
            bool volatility = !UseVolatilityFilter || trueRange[0] > historicalAtr;

            //regime_filter
            bool regime = !UseRegimeFilter || RegimeFilter();

            //filter_adx
            bool adx = !UseAdxFilter || adxFilter.Update(High, Low, source) > AdxThreshold;

            bool filterAll = volatility && regime && adx;

            //signal
            int previousSignal = Past(signalSeries, 1);
            int signal = (prediction > 0 && filterAll) ? 1 : ((prediction < 0 && filterAll) ? -1 : previousSignal);
            signalSeries[0] = signal;

            //barsHeld
            bool isDifferentSignalType = bar > 0 && signal != previousSignal;
            barsHeldSeries[0] = isDifferentSignalType ? 0 : (bar > 0 ? barsHeldSeries[1] : 0) + 1;
            bool isHeldFourBars = barsHeldSeries[0] == Horizon;
            bool isHeldLessThanFourBars = barsHeldSeries[0] > 0 && barsHeldSeries[0] < Horizon;

            //isEmaUptrend, isSmaUptrend
            double emaValue = UseEmaFilter ? emaFilter.Update(Close) : double.NaN;
            double smaValue = UseSmaFilter ? PineMa.Mean(this, Close, SmaPeriod) : double.NaN;
            emaUp[0] = !UseEmaFilter || Close[0] > emaValue;
            emaDown[0] = !UseEmaFilter || Close[0] < emaValue;
            smaUp[0] = !UseSmaFilter || Close[0] > smaValue;
            smaDown[0] = !UseSmaFilter || Close[0] < smaValue;

            bool isBuySignal = signal == 1 && emaUp[0] && smaUp[0];
            bool isSellSignal = signal == -1 && emaDown[0] && smaDown[0];
            bool isLastSignalBuy = Past(signalSeries, Horizon) == 1 && Past(emaUp, Horizon) && Past(smaUp, Horizon);
            bool isLastSignalSell = Past(signalSeries, Horizon) == -1 && Past(emaDown, Horizon) && Past(smaDown, Horizon);
            bool isNewBuySignal = isBuySignal && isDifferentSignalType;
            bool isNewSellSignal = isSellSignal && isDifferentSignalType;

            //rationalQuadratic, gaussian
            double yhat1 = RationalQuadratic();
            double yhat2 = Gaussian(KernelLookback - KernelLag);
            double yhat1Previous = Past(yhat1Series, 1);
            double yhat1Before = Past(yhat1Series, 2);
            double yhat2Previous = Past(yhat2Series, 1);
            yhat1Series[0] = yhat1;
            yhat2Series[0] = yhat2;

            bool wasBearishRate = yhat1Before > yhat1Previous;
            bool wasBullishRate = yhat1Before < yhat1Previous;
            bool isBearishRate = yhat1Previous > yhat1;
            bool isBullishRate = yhat1Previous < yhat1;
            bool isBearishChange = isBearishRate && wasBullishRate;
            bool isBullishChange = isBullishRate && wasBearishRate;

            //ta.crossover, ta.crossunder
            bool isBullishCrossAlert = yhat2 > yhat1 && yhat2Previous <= yhat1Previous;
            bool isBearishCrossAlert = yhat2 < yhat1 && yhat2Previous >= yhat1Previous;
            bool isBullishSmooth = yhat2 >= yhat1;
            bool isBearishSmooth = yhat2 <= yhat1;

            bool alertBullish = UseKernelSmoothing ? isBullishCrossAlert : isBullishChange;
            bool alertBearish = UseKernelSmoothing ? isBearishCrossAlert : isBearishChange;
            bool isBullish = !UseKernelFilter || (UseKernelSmoothing ? isBullishSmooth : isBullishRate);
            bool isBearish = !UseKernelFilter || (UseKernelSmoothing ? isBearishSmooth : isBearishRate);

            //startLongTrade, startShortTrade
            bool startLongTrade = isNewBuySignal && isBullish && emaUp[0] && smaUp[0];
            bool startShortTrade = isNewSellSignal && isBearish && emaDown[0] && smaDown[0];
            startLongSeries[0] = startLongTrade;
            startShortSeries[0] = startShortTrade;

            //ta.barssince
            lastStartLong[0] = startLongTrade ? bar : (bar > 0 ? lastStartLong[1] : -1);
            lastStartShort[0] = startShortTrade ? bar : (bar > 0 ? lastStartShort[1] : -1);
            lastAlertBullish[0] = alertBullish ? bar : (bar > 0 ? lastAlertBullish[1] : -1);
            lastAlertBearish[0] = alertBearish ? bar : (bar > 0 ? lastAlertBearish[1] : -1);
            int barsSinceGreenEntry = BarsSince(lastStartLong);
            int barsSinceRedEntry = BarsSince(lastStartShort);
            int barsSinceRedExit = BarsSince(lastAlertBullish);
            int barsSinceGreenExit = BarsSince(lastAlertBearish);

            //isValidShortExit, isValidLongExit
            bool isValidShortExit = barsSinceRedExit >= 0 && barsSinceRedEntry >= 0 && barsSinceRedExit > barsSinceRedEntry;
            bool isValidLongExit = barsSinceGreenExit >= 0 && barsSinceGreenEntry >= 0 && barsSinceGreenExit > barsSinceGreenEntry;
            validShortExit[0] = isValidShortExit;
            validLongExit[0] = isValidLongExit;

            //endLongTradeDynamic, endShortTradeDynamic
            bool endLongTradeDynamic = isBearishChange && Past(validLongExit, 1);
            bool endShortTradeDynamic = isBullishChange && Past(validShortExit, 1);

            //endLongTradeStrict, endShortTradeStrict
            bool endLongTradeStrict = ((isHeldFourBars && isLastSignalBuy)
                || (isHeldLessThanFourBars && isNewSellSignal && isLastSignalBuy)) && Past(startLongSeries, Horizon);
            bool endShortTradeStrict = ((isHeldFourBars && isLastSignalSell)
                || (isHeldLessThanFourBars && isNewBuySignal && isLastSignalSell)) && Past(startShortSeries, Horizon);

            //isDynamicExitValid
            bool isDynamicExitValid = !UseEmaFilter && !UseSmaFilter && !UseKernelSmoothing;
            bool endLongTrade = UseDynamicExits && isDynamicExitValid ? endLongTradeDynamic : endLongTradeStrict;
            bool endShortTrade = UseDynamicExits && isDynamicExitValid ? endShortTradeDynamic : endShortTradeStrict;

            //plot
            if (double.IsNaN(yhat1))
                Values[0].Reset();
            else
                Values[0][0] = yhat1;
            PlotBrushes[0][0] = !ShowKernelEstimate ? Brushes.Transparent
                : (UseKernelSmoothing ? (isBullishSmooth ? lineGreen : lineRed) : (isBullishRate ? lineGreen : lineRed));

            //plotshape
            if (startLongTrade)
                Draw.ArrowUp(this, "LC_Buy_" + bar, true, 0, Low[0] - 2 * TickSize, PredictionBrush(prediction));
            if (startShortTrade)
                Draw.ArrowDown(this, "LC_Sell_" + bar, true, 0, High[0] + 2 * TickSize, PredictionBrush(prediction));
            if (ShowExits && endLongTrade)
                Draw.Text(this, "LC_StopBuy_" + bar, "x", 0, High[0], exitTeal);
            if (ShowExits && endShortTrade)
                Draw.Text(this, "LC_StopSell_" + bar, "x", 0, Low[0], exitRed);

            //alertcondition
            if (State == State.Realtime && EnableSoundAlerts)
            {
                if (startLongTrade)
                    Alert("LC_OpenLong", Priority.High, "Lorentzian Classification: Open Long", BuySoundFile, 5, Brushes.Black, Brushes.Lime);
                if (startShortTrade)
                    Alert("LC_OpenShort", Priority.High, "Lorentzian Classification: Open Short", SellSoundFile, 5, Brushes.Black, Brushes.Red);
                if (endLongTrade)
                    Alert("LC_CloseLong", Priority.Medium, "Lorentzian Classification: Close Long", ExitSoundFile, 5, Brushes.Black, Brushes.Gray);
                if (endShortTrade)
                    Alert("LC_CloseShort", Priority.Medium, "Lorentzian Classification: Close Short", ExitSoundFile, 5, Brushes.Black, Brushes.Gray);
            }

            //label.new
            if (ShowBarPredictions && bar >= Bars.Count - MaxLabels)
            {
                double atrSpaced = trueRange[0];
                double y = UseAtrOffset
                    ? (prediction > 0 ? High[0] + atrSpaced : Low[0] - atrSpaced)
                    : (prediction > 0 ? High[0] + Median[0] * BarPredictionsOffset / 20.0 : Low[0] - Median[0] * BarPredictionsOffset / 30.0);
                Draw.Text(this, "LC_Pred_" + bar, ((int)prediction).ToString(), 0, y, PredictionBrush(prediction));
            }
            //max_labels_count
            if (State == State.Realtime && bar >= MaxLabels)
                RemoveDrawObject("LC_Pred_" + (bar - MaxLabels));

            //barcolor
            if (ShowBarColors)
            {
                Brush barBrush = BarColorScheme == LcBarColorScheme.Solid ? SolidBarBrush(prediction)
                    : (prediction > 0 ? barTeal : (prediction < 0 ? barRed : barGray));
                BarBrushes[0] = barBrush;
                CandleOutlineBrushes[0] = barBrush;
            }
        }

        private double ReadSource()
        {
            switch (PriceSource)
            {
                case LcPriceSource.Open: return Open[0];
                case LcPriceSource.High: return High[0];
                case LcPriceSource.Low: return Low[0];
                case LcPriceSource.HL2: return (High[0] + Low[0]) / 2.0;
                case LcPriceSource.HLC3: return (High[0] + Low[0] + Close[0]) / 3.0;
                case LcPriceSource.OHLC4: return (Open[0] + High[0] + Low[0] + Close[0]) / 4.0;
                case LcPriceSource.HLCC4: return (High[0] + Low[0] + 2 * Close[0]) / 4.0;
                default: return Close[0];
            }
        }

        //get_lorentzian_distance
        private double LorentzianDistance(int index)
        {
            double sum = 0;
            for (int f = 0; f < FeatureCount; f++)
                sum += Math.Log(1 + Math.Abs(current[f] - features[f][index]));
            return sum;
        }

        //regime_filter
        private bool RegimeFilter()
        {
            double src = ohlc4Series[0];
            double srcPrevious = Past(ohlc4Series, 1);
            double klmfPrevious = Past(regimeKlmf, 1);

            double value1 = 0.2 * (src - srcPrevious) + 0.8 * Nz(Past(regimeValue1, 1));
            double value2 = 0.1 * (High[0] - Low[0]) + 0.8 * Nz(Past(regimeValue2, 1));
            double omega = Math.Abs(value1 / value2);
            double alpha = (-Math.Pow(omega, 2) + Math.Sqrt(Math.Pow(omega, 4) + 16 * Math.Pow(omega, 2))) / 8;
            double klmf = alpha * src + (1 - alpha) * Nz(klmfPrevious);
            double absCurveSlope = Math.Abs(klmf - klmfPrevious);

            regimeValue1[0] = value1;
            regimeValue2[0] = value2;
            regimeKlmf[0] = klmf;
            regimeSlope[0] = absCurveSlope;

            double exponentialAverageAbsCurveSlope = regimeAverage.Update(regimeSlope);
            double normalizedSlopeDecline = (absCurveSlope - exponentialAverageAbsCurveSlope) / exponentialAverageAbsCurveSlope;
            return normalizedSlopeDecline >= RegimeThreshold;
        }

        //rationalQuadratic
        private double RationalQuadratic()
        {
            int reach = 1 + KernelRegressionLevel;
            if (CurrentBar < reach)
                return double.NaN;

            double currentWeight = 0;
            double cumulativeWeight = 0;
            for (int i = 0; i <= reach; i++)
            {
                double w = Math.Pow(1 + (i * (double)i) / ((double)KernelLookback * KernelLookback * 2 * KernelRelativeWeight), -KernelRelativeWeight);
                currentWeight += source[i] * w;
                cumulativeWeight += w;
            }
            return currentWeight / cumulativeWeight;
        }

        //gaussian
        private double Gaussian(int lookback)
        {
            int reach = 1 + KernelRegressionLevel;
            if (CurrentBar < reach)
                return double.NaN;

            double currentWeight = 0;
            double cumulativeWeight = 0;
            for (int i = 0; i <= reach; i++)
            {
                double w = Math.Exp(-(i * (double)i) / (2.0 * lookback * lookback));
                currentWeight += source[i] * w;
                cumulativeWeight += w;
            }
            return currentWeight / cumulativeWeight;
        }

        //nz
        private static double Nz(double value)
        {
            return double.IsNaN(value) ? 0 : value;
        }

        private double Past(Series<double> series, int barsAgo)
        {
            return CurrentBar >= barsAgo ? series[barsAgo] : double.NaN;
        }

        private int Past(Series<int> series, int barsAgo)
        {
            return CurrentBar >= barsAgo ? series[barsAgo] : 0;
        }

        private bool Past(Series<bool> series, int barsAgo)
        {
            return CurrentBar >= barsAgo && series[barsAgo];
        }

        //ta.barssince
        private int BarsSince(Series<int> lastTrue)
        {
            return lastTrue[0] < 0 ? -1 : CurrentBar - lastTrue[0];
        }

        private static Brush Shade(Color color, double opacity)
        {
            SolidColorBrush brush = new SolidColorBrush(color) { Opacity = opacity };
            brush.Freeze();
            return brush;
        }

        private void BuildBrushes()
        {
            tealLadder = new Brush[11];
            redLadder = new Brush[11];
            for (int k = 0; k <= 10; k++)
            {
                double opacity = k >= 9 ? 1.0 : (k + 1) / 10.0;
                tealLadder[k] = Shade(Teal, opacity);
                redLadder[k] = Shade(Red, opacity);
            }

            solidGreen = new Brush[10];
            solidRed = new Brush[10];
            for (int k = 0; k <= 9; k++)
            {
                double frac = (k + 1) / 10.0;
                solidGreen[k] = Shade(Color.FromRgb((byte)(int)(255 - frac * 255), (byte)(int)(255 - frac * (255 - 153)), (byte)(int)(255 - frac * (255 - 136))), 1.0);
                solidRed[k] = Shade(Color.FromRgb((byte)(int)(255 - frac * (255 - 204)), (byte)(int)(255 - frac * (255 - 51)), (byte)(int)(255 - frac * (255 - 17))), 1.0);
            }

            tealFull = Shade(Teal, 1.0);
            redFull = Shade(Red, 1.0);
            neutralBrush = Shade(Gray, 0.75);
            exitTeal = Shade(Teal, UseConfidenceGradient ? 0.8 : 1.0);
            exitRed = Shade(Red, UseConfidenceGradient ? 0.8 : 1.0);
            barTeal = Shade(Teal, UseConfidenceGradient ? 0.5 : 0.7);
            barRed = Shade(Red, UseConfidenceGradient ? 0.5 : 0.7);
            barGray = Shade(Gray, UseConfidenceGradient ? 0.5 : 0.7);
            lineGreen = Shade(Teal, 0.8);
            lineRed = Shade(Red, 0.8);
        }

        //color_green, color_red
        private Brush PredictionBrush(double prediction)
        {
            if (prediction == 0)
                return neutralBrush;
            if (!UseConfidenceGradient)
                return prediction > 0 ? tealFull : redFull;

            int key = Math.Min((int)Math.Abs(prediction), 10);
            return prediction > 0 ? tealLadder[key] : redLadder[key];
        }

        //solid_bar_color
        private Brush SolidBarBrush(double prediction)
        {
            if (prediction == 0)
                return Shade(Gray, 1.0);

            double compression = Math.Max((double)NeighborsCount / ColorCompression, 1.0);
            int index = (int)Math.Min(Math.Floor(Math.Abs(prediction) / compression * 9.0 + 0.5), 9.0);
            return prediction > 0 ? solidGreen[index] : solidRed[index];
        }

        //ta.ema, ta.rma
        private class PineMa
        {
            private readonly NinjaScriptBase owner;
            private readonly int length;
            private readonly double alpha;
            public readonly Series<double> Value;

            public PineMa(NinjaScriptBase owner, int length, bool wilder)
            {
                this.owner = owner;
                this.length = length;
                alpha = wilder ? 1.0 / length : 2.0 / (length + 1);
                Value = new Series<double>(owner, MaximumBarsLookBack.Infinite);
            }

            public double Update(ISeries<double> input)
            {
                double previous = owner.CurrentBar > 0 ? Value[1] : double.NaN;
                double result = double.IsNaN(previous)
                    ? Mean(owner, input, length)
                    : alpha * input[0] + (1 - alpha) * previous;
                Value[0] = result;
                return result;
            }

            //ta.sma
            public static double Mean(NinjaScriptBase owner, ISeries<double> input, int length)
            {
                if (owner.CurrentBar < length - 1)
                    return double.NaN;

                double sum = 0;
                for (int i = 0; i < length; i++)
                    sum += input[i];
                return sum / length;
            }
        }

        //n_adx, filter_adx
        private class PineDmi
        {
            private readonly NinjaScriptBase owner;
            private readonly int length;
            private readonly Series<double> trSmooth, plusSmooth, minusSmooth, dx;
            private readonly PineMa adx;

            public PineDmi(NinjaScriptBase owner, int length)
            {
                this.owner = owner;
                this.length = length;
                trSmooth = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                plusSmooth = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                minusSmooth = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                dx = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                adx = new PineMa(owner, length, true);
            }

            public double Update(ISeries<double> high, ISeries<double> low, ISeries<double> close)
            {
                bool hasPrevious = owner.CurrentBar > 0;
                double previousHigh = hasPrevious ? high[1] : 0;
                double previousLow = hasPrevious ? low[1] : 0;
                double previousClose = hasPrevious ? close[1] : 0;

                double tr = Math.Max(Math.Max(high[0] - low[0], Math.Abs(high[0] - previousClose)), Math.Abs(low[0] - previousClose));
                double up = high[0] - previousHigh;
                double down = previousLow - low[0];
                double directionalMovementPlus = up > down ? Math.Max(up, 0) : 0;
                double negMovement = down > up ? Math.Max(down, 0) : 0;

                double trPrevious = hasPrevious ? trSmooth[1] : 0;
                double plusPrevious = hasPrevious ? plusSmooth[1] : 0;
                double minusPrevious = hasPrevious ? minusSmooth[1] : 0;
                trSmooth[0] = trPrevious - trPrevious / length + tr;
                plusSmooth[0] = plusPrevious - plusPrevious / length + directionalMovementPlus;
                minusSmooth[0] = minusPrevious - minusPrevious / length + negMovement;

                double diPositive = plusSmooth[0] / trSmooth[0] * 100;
                double diNegative = minusSmooth[0] / trSmooth[0] * 100;
                dx[0] = Math.Abs(diPositive - diNegative) / (diPositive + diNegative) * 100;
                return adx.Update(dx);
            }
        }

        //series_from
        private class FeatureSlot
        {
            private readonly Indicator owner;
            private readonly LcFeatureType type;
            private readonly int paramA;
            private readonly int paramB;
            private double historicMin = 10e10;
            private double historicMax = -10e10;

            private Series<double> up, down, rsi, cci, absDiff, ci;
            private PineMa rmaUp, rmaDown, smooth, ema1, ema2, wt1;
            private PineDmi dmi;

            public FeatureSlot(Indicator owner, LcFeatureType type, int paramA, int paramB)
            {
                this.owner = owner;
                this.type = type;
                this.paramA = paramA;
                this.paramB = paramB;

                switch (type)
                {
                    case LcFeatureType.RSI:
                        up = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                        down = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                        rsi = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                        rmaUp = new PineMa(owner, paramA, true);
                        rmaDown = new PineMa(owner, paramA, true);
                        smooth = new PineMa(owner, paramB, false);
                        break;
                    case LcFeatureType.CCI:
                        cci = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                        smooth = new PineMa(owner, paramB, false);
                        break;
                    case LcFeatureType.WT:
                        absDiff = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                        ci = new Series<double>(owner, MaximumBarsLookBack.Infinite);
                        ema1 = new PineMa(owner, paramA, false);
                        ema2 = new PineMa(owner, paramA, false);
                        wt1 = new PineMa(owner, paramB, false);
                        break;
                    default:
                        dmi = new PineDmi(owner, paramA);
                        break;
                }
            }

            public double Compute()
            {
                switch (type)
                {
                    case LcFeatureType.RSI:
                    {
                        //n_rsi
                        double change = owner.CurrentBar > 0 ? owner.Close[0] - owner.Close[1] : double.NaN;
                        up[0] = Math.Max(change, 0);
                        down[0] = Math.Max(-change, 0);
                        double upAverage = rmaUp.Update(up);
                        double downAverage = rmaDown.Update(down);
                        rsi[0] = downAverage == 0 ? 100 : (upAverage == 0 ? 0 : 100 - 100 / (1 + upAverage / downAverage));
                        return Rescale(smooth.Update(rsi), 0, 100, 0, 1);
                    }
                    case LcFeatureType.CCI:
                    {
                        //n_cci
                        cci[0] = Cci(owner.Close, paramA);
                        return Normalize(smooth.Update(cci));
                    }
                    case LcFeatureType.WT:
                    {
                        //n_wt
                        double hlc3 = owner.Typical[0];
                        double ema1Value = ema1.Update(owner.Typical);
                        absDiff[0] = Math.Abs(hlc3 - ema1Value);
                        double ema2Value = ema2.Update(absDiff);
                        ci[0] = (hlc3 - ema1Value) / (0.015 * ema2Value);
                        double wt1Value = wt1.Update(ci);
                        double wt2Value = PineMa.Mean(owner, wt1.Value, 4);
                        return Normalize(wt1Value - wt2Value);
                    }
                    default:
                        //n_adx
                        return Rescale(dmi.Update(owner.High, owner.Low, owner.Close), 0, 100, 0, 1);
                }
            }

            //ta.cci
            private double Cci(ISeries<double> input, int length)
            {
                double mean = PineMa.Mean(owner, input, length);
                if (double.IsNaN(mean))
                    return double.NaN;

                double deviation = 0;
                for (int i = 0; i < length; i++)
                    deviation += Math.Abs(input[i] - mean);
                deviation /= length;
                return (input[0] - mean) / (0.015 * deviation);
            }

            //normalize
            private double Normalize(double value)
            {
                historicMin = Math.Min(double.IsNaN(value) ? historicMin : value, historicMin);
                historicMax = Math.Max(double.IsNaN(value) ? historicMax : value, historicMax);
                return (value - historicMin) / Math.Max(historicMax - historicMin, 10e-10);
            }

            //rescale
            private static double Rescale(double value, double oldMin, double oldMax, double newMin, double newMax)
            {
                return newMin + (newMax - newMin) * (value - oldMin) / Math.Max(oldMax - oldMin, 10e-10);
            }
        }

        #region Properties

        [NinjaScriptProperty]
        [Display(Name = "Source", GroupName = "01 General Settings", Order = 1)]
        public LcPriceSource PriceSource { get; set; }

        [NinjaScriptProperty]
        [Range(1, 100)]
        [Display(Name = "Neighbors Count", GroupName = "01 General Settings", Order = 2)]
        public int NeighborsCount { get; set; }

        [NinjaScriptProperty]
        [Range(2, 1000000)]
        [Display(Name = "Max Bars Back", GroupName = "01 General Settings", Order = 3)]
        public int MaxBarsBack { get; set; }

        [NinjaScriptProperty]
        [Range(1, 10)]
        [Display(Name = "Color Compression", GroupName = "01 General Settings", Order = 4)]
        public int ColorCompression { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show Default Exits", GroupName = "01 General Settings", Order = 5)]
        public bool ShowExits { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use Dynamic Exits", GroupName = "01 General Settings", Order = 6)]
        public bool UseDynamicExits { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Include Full History", GroupName = "01 General Settings", Order = 7)]
        public bool IncludeFullHistory { get; set; }

        [NinjaScriptProperty]
        [Range(2, 5)]
        [Display(Name = "Feature Count", GroupName = "02 Feature Engineering", Order = 1)]
        public int FeatureCount { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 1", GroupName = "02 Feature Engineering", Order = 2)]
        public LcFeatureType F1Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 1 Parameter A", GroupName = "02 Feature Engineering", Order = 3)]
        public int F1ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 1 Parameter B", GroupName = "02 Feature Engineering", Order = 4)]
        public int F1ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 2", GroupName = "02 Feature Engineering", Order = 5)]
        public LcFeatureType F2Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 2 Parameter A", GroupName = "02 Feature Engineering", Order = 6)]
        public int F2ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 2 Parameter B", GroupName = "02 Feature Engineering", Order = 7)]
        public int F2ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 3", GroupName = "02 Feature Engineering", Order = 8)]
        public LcFeatureType F3Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 3 Parameter A", GroupName = "02 Feature Engineering", Order = 9)]
        public int F3ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 3 Parameter B", GroupName = "02 Feature Engineering", Order = 10)]
        public int F3ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 4", GroupName = "02 Feature Engineering", Order = 11)]
        public LcFeatureType F4Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 4 Parameter A", GroupName = "02 Feature Engineering", Order = 12)]
        public int F4ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 4 Parameter B", GroupName = "02 Feature Engineering", Order = 13)]
        public int F4ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 5", GroupName = "02 Feature Engineering", Order = 14)]
        public LcFeatureType F5Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 5 Parameter A", GroupName = "02 Feature Engineering", Order = 15)]
        public int F5ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, 500)]
        [Display(Name = "Feature 5 Parameter B", GroupName = "02 Feature Engineering", Order = 16)]
        public int F5ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use Volatility Filter", GroupName = "03 Filters", Order = 1)]
        public bool UseVolatilityFilter { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use Regime Filter", GroupName = "03 Filters", Order = 2)]
        public bool UseRegimeFilter { get; set; }

        [NinjaScriptProperty]
        [Range(-10.0, 10.0)]
        [Display(Name = "Regime Threshold", GroupName = "03 Filters", Order = 3)]
        public double RegimeThreshold { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use ADX Filter", GroupName = "03 Filters", Order = 4)]
        public bool UseAdxFilter { get; set; }

        [NinjaScriptProperty]
        [Range(0, 100)]
        [Display(Name = "ADX Threshold", GroupName = "03 Filters", Order = 5)]
        public int AdxThreshold { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use EMA Filter", GroupName = "03 Filters", Order = 6)]
        public bool UseEmaFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "EMA Period", GroupName = "03 Filters", Order = 7)]
        public int EmaPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use SMA Filter", GroupName = "03 Filters", Order = 8)]
        public bool UseSmaFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, 1000)]
        [Display(Name = "SMA Period", GroupName = "03 Filters", Order = 9)]
        public int SmaPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Trade with Kernel", GroupName = "04 Kernel Settings", Order = 1)]
        public bool UseKernelFilter { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show Kernel Estimate", GroupName = "04 Kernel Settings", Order = 2)]
        public bool ShowKernelEstimate { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enhance Kernel Smoothing", GroupName = "04 Kernel Settings", Order = 3)]
        public bool UseKernelSmoothing { get; set; }

        [NinjaScriptProperty]
        [Range(3, 500)]
        [Display(Name = "Lookback Window", GroupName = "04 Kernel Settings", Order = 4)]
        public int KernelLookback { get; set; }

        [NinjaScriptProperty]
        [Range(0.25, 100.0)]
        [Display(Name = "Relative Weighting", GroupName = "04 Kernel Settings", Order = 5)]
        public double KernelRelativeWeight { get; set; }

        [NinjaScriptProperty]
        [Range(0, 500)]
        [Display(Name = "Regression Level", GroupName = "04 Kernel Settings", Order = 6)]
        public int KernelRegressionLevel { get; set; }

        [NinjaScriptProperty]
        [Range(1, 20)]
        [Display(Name = "Lag", GroupName = "04 Kernel Settings", Order = 7)]
        public int KernelLag { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show Bar Colors", GroupName = "05 Display Settings", Order = 1)]
        public bool ShowBarColors { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Show Bar Prediction Values", GroupName = "05 Display Settings", Order = 2)]
        public bool ShowBarPredictions { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use ATR Offset", GroupName = "05 Display Settings", Order = 3)]
        public bool UseAtrOffset { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 100.0)]
        [Display(Name = "Bar Prediction Offset", GroupName = "05 Display Settings", Order = 4)]
        public double BarPredictionsOffset { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use Confidence Gradient", GroupName = "05 Display Settings", Order = 5)]
        public bool UseConfidenceGradient { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Bar Color Scheme", GroupName = "05 Display Settings", Order = 6)]
        public LcBarColorScheme BarColorScheme { get; set; }

        [NinjaScriptProperty]
        [Range(1, 5000)]
        [Display(Name = "Max Prediction Labels", GroupName = "05 Display Settings", Order = 7)]
        public int MaxLabels { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enable Sound Alerts", GroupName = "06 Alerts", Order = 1)]
        public bool EnableSoundAlerts { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Buy Sound File", GroupName = "06 Alerts", Order = 2)]
        public string BuySoundFile { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Sell Sound File", GroupName = "06 Alerts", Order = 3)]
        public string SellSoundFile { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Exit Sound File", GroupName = "06 Alerts", Order = 4)]
        public string ExitSoundFile { get; set; }

        [Browsable(false)]
        [XmlIgnore]
        public Series<double> KernelEstimate
        {
            get { Update(); return yhat1Series; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<int> Signal
        {
            get { Update(); return signalSeries; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<double> Prediction
        {
            get { Update(); return predictionSeries; }
        }

        #endregion
    }
}
