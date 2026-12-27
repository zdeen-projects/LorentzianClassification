//This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
//If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//Based on "Machine Learning: Lorentzian Classification" (c) jdehorty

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
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

public enum LcPriceSource { Close, Open, High, Low, HL2, HLC3, OHLC4, HLCC4 }
public enum LcFeatureType { RSI, WT, CCI, ADX }
public enum LcBarColorScheme { Default, Solid }

namespace NinjaTrader.NinjaScript.Indicators
{
    public class LorentzianClassification : Indicator
    {
        private const int MaxLabels = 500;

        private Feature[] features;
        private List<int> trainingLabels;
        private List<double> distances;
        private List<int> predictions;

        private PineMa historicalAtr, slopeAverage, emaFilter;
        private PineDmi adxFilter;
        private double value1, value2, klmf;
        private int barsHeld;
        private int lastLongEntry, lastShortEntry, lastKernelBullish, lastKernelBearish;
        private bool isValidLongExit, isValidShortExit;

        private Series<double> source, yhat1, yhat2, prediction, backtestStream;
        private Series<int> signal;
        private Series<bool> isUptrend, isDowntrend;
        private Series<bool> startLongTrade, startShortTrade, endLongTrade, endShortTrade;

        private Brush[] greens, reds, solidGreens, solidReds;
        private Brush neutral, barGreen, barRed, barNeutral, solidNeutral, kernelGreen, kernelRed, exitGreen, exitRed;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Machine Learning: Lorentzian Classification";
                Name = "LorentzianClassification";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                IsSuspendedWhileInactive = false;

                PriceSource = LcPriceSource.Close;
                NeighborsCount = 8;
                MaxBarsBack = 2000;
                UseDynamicExits = false;
                IncludeFullHistory = false;

                FeatureCount = 5;
                F1Type = LcFeatureType.RSI;
                F1ParamA = 14;
                F1ParamB = 1;
                F2Type = LcFeatureType.WT;
                F2ParamA = 10;
                F2ParamB = 11;
                F3Type = LcFeatureType.CCI;
                F3ParamA = 20;
                F3ParamB = 1;
                F4Type = LcFeatureType.ADX;
                F4ParamA = 20;
                F4ParamB = 2;
                F5Type = LcFeatureType.RSI;
                F5ParamA = 9;
                F5ParamB = 1;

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
                UseKernelSmoothing = false;
                KernelLookback = 8;
                KernelRelativeWeight = 8;
                KernelRegressionLevel = 25;
                KernelLag = 2;
                ShowKernelEstimate = true;

                ShowExits = false;
                ShowBarColors = true;
                ShowBarPredictions = true;
                UseAtrOffset = true;
                BarPredictionsOffset = 0;
                UseConfidenceGradient = true;
                BarColorScheme = LcBarColorScheme.Default;
                ColorCompression = 1;

                EnableSoundAlerts = true;
                BuySoundFile = NinjaTrader.Core.Globals.InstallDir + @"\sounds\Alert2.wav";
                SellSoundFile = NinjaTrader.Core.Globals.InstallDir + @"\sounds\Alert1.wav";
                ExitSoundFile = NinjaTrader.Core.Globals.InstallDir + @"\sounds\Alert4.wav";

                AddPlot(new Stroke(Brushes.DodgerBlue, 2), PlotStyle.Line, "KernelEstimate");
            }
            else if (State == State.Configure)
            {
                Calculate = Calculate.OnBarClose;
            }
            else if (State == State.DataLoaded)
            {
                features = new[]
                {
                    new Feature(F1Type, F1ParamA, F1ParamB),
                    new Feature(F2Type, F2ParamA, F2ParamB),
                    new Feature(F3Type, F3ParamA, F3ParamB),
                    new Feature(F4Type, F4ParamA, F4ParamB),
                    new Feature(F5Type, F5ParamA, F5ParamB)
                };
                trainingLabels = new List<int>();
                distances = new List<double>();
                predictions = new List<int>();

                historicalAtr = new PineMa(10, 1.0 / 10);
                slopeAverage = new PineMa(200, 2.0 / 201);
                emaFilter = new PineMa(EmaPeriod, 2.0 / (EmaPeriod + 1));
                adxFilter = new PineDmi(14);
                klmf = double.NaN;
                lastLongEntry = lastShortEntry = lastKernelBullish = lastKernelBearish = -1;

                source = new Series<double>(this, MaximumBarsLookBack.Infinite);
                yhat1 = new Series<double>(this, MaximumBarsLookBack.Infinite);
                yhat2 = new Series<double>(this, MaximumBarsLookBack.Infinite);
                prediction = new Series<double>(this, MaximumBarsLookBack.Infinite);
                backtestStream = new Series<double>(this, MaximumBarsLookBack.Infinite);
                signal = new Series<int>(this, MaximumBarsLookBack.Infinite);
                isUptrend = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                isDowntrend = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                startLongTrade = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                startShortTrade = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                endLongTrade = new Series<bool>(this, MaximumBarsLookBack.Infinite);
                endShortTrade = new Series<bool>(this, MaximumBarsLookBack.Infinite);

                CreateBrushes();
            }
        }

        protected override void OnBarUpdate()
        {
            source[0] = GetSource();
            double previousClose = CurrentBar > 0 ? Close[1] : double.NaN;

            //True Range
            double trueRange = High[0] - Low[0];
            if (CurrentBar > 0)
                trueRange = Math.Max(trueRange, Math.Max(Math.Abs(High[0] - previousClose), Math.Abs(Low[0] - previousClose)));

            //Features
            foreach (Feature feature in features)
                feature.Update(Open[0], High[0], Low[0], Close[0]);

            //Training Labels
            int label = 0;
            if (CurrentBar >= 4)
                label = source[4] < source[0] ? -1 : source[4] > source[0] ? 1 : 0;
            trainingLabels.Add(label);

            prediction[0] = Classify();

            //Filters
            double averageRange = historicalAtr.Update(trueRange);
            bool volatility = trueRange > averageRange;
            bool regime = RegimeFilter();
            bool adx = adxFilter.Update(High[0], Low[0], source[0]) > AdxThreshold;
            bool filterAll = (volatility || !UseVolatilityFilter) && (regime || !UseRegimeFilter) && (adx || !UseAdxFilter);

            double ema = emaFilter.Update(Close[0]);
            double sma = UseSmaFilter ? SimpleAverage(SmaPeriod) : 0;
            isUptrend[0] = (!UseEmaFilter || Close[0] > ema) && (!UseSmaFilter || Close[0] > sma);
            isDowntrend[0] = (!UseEmaFilter || Close[0] < ema) && (!UseSmaFilter || Close[0] < sma);

            //Signal
            int previousSignal = CurrentBar > 0 ? signal[1] : 0;
            signal[0] = prediction[0] > 0 && filterAll ? 1 : prediction[0] < 0 && filterAll ? -1 : previousSignal;
            bool isDifferentSignal = CurrentBar > 0 && signal[0] != previousSignal;
            bool isNewBuySignal = isDifferentSignal && signal[0] == 1 && isUptrend[0];
            bool isNewSellSignal = isDifferentSignal && signal[0] == -1 && isDowntrend[0];

            //Bars Held
            barsHeld = isDifferentSignal ? 0 : barsHeld + 1;
            bool isHeldFourBars = barsHeld == 4;
            bool isHeldLessThanFourBars = barsHeld > 0 && barsHeld < 4;

            //Kernel Regression
            yhat1[0] = RationalQuadratic(KernelLookback, KernelRelativeWeight, KernelRegressionLevel);
            yhat2[0] = Gaussian(KernelLookback - KernelLag, KernelRegressionLevel);
            double yhat1Prior = CurrentBar > 0 ? yhat1[1] : double.NaN;
            double yhat1Prior2 = CurrentBar > 1 ? yhat1[2] : double.NaN;
            double yhat2Prior = CurrentBar > 0 ? yhat2[1] : double.NaN;

            //Kernel Rates of Change
            bool isBullishRate = yhat1Prior < yhat1[0];
            bool isBearishRate = yhat1Prior > yhat1[0];
            bool isBullishChange = isBullishRate && yhat1Prior2 > yhat1Prior;
            bool isBearishChange = isBearishRate && yhat1Prior2 < yhat1Prior;

            //Kernel Crossovers
            bool isBullishCross = yhat2[0] > yhat1[0] && yhat2Prior <= yhat1Prior;
            bool isBearishCross = yhat2[0] < yhat1[0] && yhat2Prior >= yhat1Prior;
            bool isBullishKernel = UseKernelSmoothing ? yhat2[0] >= yhat1[0] : isBullishRate;
            bool isBearishKernel = UseKernelSmoothing ? yhat2[0] <= yhat1[0] : isBearishRate;

            //Entries
            startLongTrade[0] = isNewBuySignal && (isBullishKernel || !UseKernelFilter);
            startShortTrade[0] = isNewSellSignal && (isBearishKernel || !UseKernelFilter);

            //Dynamic Exits
            bool endLongDynamic = isBearishChange && isValidLongExit;
            bool endShortDynamic = isBullishChange && isValidShortExit;
            if (startLongTrade[0])
                lastLongEntry = CurrentBar;
            if (startShortTrade[0])
                lastShortEntry = CurrentBar;
            if (UseKernelSmoothing ? isBullishCross : isBullishChange)
                lastKernelBullish = CurrentBar;
            if (UseKernelSmoothing ? isBearishCross : isBearishChange)
                lastKernelBearish = CurrentBar;
            isValidLongExit = lastKernelBearish >= 0 && lastKernelBearish < lastLongEntry;
            isValidShortExit = lastKernelBullish >= 0 && lastKernelBullish < lastShortEntry;

            //Fixed Exits
            bool endLongStrict = false;
            bool endShortStrict = false;
            if (CurrentBar >= 4)
            {
                bool isLastSignalBuy = signal[4] == 1 && isUptrend[4];
                bool isLastSignalSell = signal[4] == -1 && isDowntrend[4];
                endLongStrict = (isHeldFourBars || (isHeldLessThanFourBars && isNewSellSignal)) && isLastSignalBuy && startLongTrade[4];
                endShortStrict = (isHeldFourBars || (isHeldLessThanFourBars && isNewBuySignal)) && isLastSignalSell && startShortTrade[4];
            }

            //Exits
            bool isDynamicExit = UseDynamicExits && !UseEmaFilter && !UseSmaFilter && !UseKernelSmoothing;
            endLongTrade[0] = isDynamicExit ? endLongDynamic : endLongStrict;
            endShortTrade[0] = isDynamicExit ? endShortDynamic : endShortStrict;

            //Backtest Stream
            backtestStream[0] = startLongTrade[0] ? 1 : endLongTrade[0] ? 2 : startShortTrade[0] ? -1 : endShortTrade[0] ? -2 : 0;

            //Kernel Plot
            if (!double.IsNaN(yhat1[0]))
            {
                Values[0][0] = yhat1[0];
                bool isGreen = UseKernelSmoothing ? yhat2[0] >= yhat1[0] : isBullishRate;
                PlotBrushes[0][0] = !ShowKernelEstimate ? Brushes.Transparent : isGreen ? kernelGreen : kernelRed;
            }

            DrawSignals(trueRange);
            PlayAlerts();
        }

        //Approximate Nearest Neighbors
        private double Classify()
        {
            int lastBarIndex = State == State.Historical ? Bars.Count - 1 : CurrentBar;
            int maxBarsBackIndex = Math.Max(lastBarIndex - MaxBarsBack, 0);
            if (CurrentBar < maxBarsBackIndex)
                return 0;

            int start = IncludeFullHistory ? 0 : maxBarsBackIndex;
            int end = Math.Min(MaxBarsBack - 1, CurrentBar);
            int step = start <= end ? 1 : -1;
            int resetIndex = (int)Math.Floor(NeighborsCount * 3 / 4.0 + 0.5);
            double lastDistance = -1;

            for (int i = start; i != end + step; i += step)
            {
                if (i % 4 == 0)
                    continue;

                double distance = LorentzianDistance(i);
                if (!(distance >= lastDistance))
                    continue;

                lastDistance = distance;
                distances.Add(distance);
                predictions.Add(trainingLabels[i]);
                if (predictions.Count > NeighborsCount)
                {
                    lastDistance = distances[resetIndex];
                    distances.RemoveAt(0);
                    predictions.RemoveAt(0);
                }
            }

            int sum = 0;
            foreach (int vote in predictions)
                sum += vote;
            return sum;
        }

        //Lorentzian Distance
        private double LorentzianDistance(int index)
        {
            double sum = 0;
            for (int f = 0; f < FeatureCount; f++)
                sum += Math.Log(1 + Math.Abs(features[f].Values[CurrentBar] - features[f].Values[index]));
            return sum;
        }

        //Regime Filter
        private bool RegimeFilter()
        {
            double ohlc4 = (Open[0] + High[0] + Low[0] + Close[0]) / 4;
            double change = CurrentBar > 0 ? ohlc4 - (Open[1] + High[1] + Low[1] + Close[1]) / 4 : double.NaN;
            value1 = 0.2 * change + 0.8 * Nz(value1);
            value2 = 0.1 * (High[0] - Low[0]) + 0.8 * Nz(value2);

            double omega = Math.Abs(value1 / value2);
            double alpha = (-Math.Pow(omega, 2) + Math.Sqrt(Math.Pow(omega, 4) + 16 * Math.Pow(omega, 2))) / 8;
            double previousKlmf = klmf;
            klmf = alpha * ohlc4 + (1 - alpha) * Nz(previousKlmf);

            double slope = Math.Abs(klmf - previousKlmf);
            double averageSlope = slopeAverage.Update(slope);
            return (slope - averageSlope) / averageSlope >= RegimeThreshold;
        }

        //Rational Quadratic Kernel
        private double RationalQuadratic(int lookback, double relativeWeight, int startAtBar)
        {
            if (CurrentBar < startAtBar + 1)
                return double.NaN;

            double weighted = 0;
            double total = 0;
            for (int i = 0; i <= startAtBar + 1; i++)
            {
                double weight = Math.Pow(1 + Math.Pow(i, 2) / (Math.Pow(lookback, 2) * 2 * relativeWeight), -relativeWeight);
                weighted += source[i] * weight;
                total += weight;
            }
            return weighted / total;
        }

        //Gaussian Kernel
        private double Gaussian(int lookback, int startAtBar)
        {
            if (CurrentBar < startAtBar + 1)
                return double.NaN;

            double weighted = 0;
            double total = 0;
            for (int i = 0; i <= startAtBar + 1; i++)
            {
                double weight = Math.Exp(-Math.Pow(i, 2) / (2 * Math.Pow(lookback, 2)));
                weighted += source[i] * weight;
                total += weight;
            }
            return weighted / total;
        }

        private double SimpleAverage(int length)
        {
            if (CurrentBar < length - 1)
                return double.NaN;

            double sum = 0;
            for (int i = 0; i < length; i++)
                sum += Close[i];
            return sum / length;
        }

        private double GetSource()
        {
            switch (PriceSource)
            {
                case LcPriceSource.Open: return Open[0];
                case LcPriceSource.High: return High[0];
                case LcPriceSource.Low: return Low[0];
                case LcPriceSource.HL2: return (High[0] + Low[0]) / 2;
                case LcPriceSource.HLC3: return (High[0] + Low[0] + Close[0]) / 3;
                case LcPriceSource.OHLC4: return (Open[0] + High[0] + Low[0] + Close[0]) / 4;
                case LcPriceSource.HLCC4: return (High[0] + Low[0] + 2 * Close[0]) / 4;
                default: return Close[0];
            }
        }

        private static double Nz(double value)
        {
            return double.IsNaN(value) ? 0 : value;
        }

        private void DrawSignals(double trueRange)
        {
            Brush brush = PredictionBrush();

            //Entry Arrows
            if (startLongTrade[0])
                Draw.ArrowUp(this, "LcBuy" + CurrentBar, true, 0, Low[0] - 2 * TickSize, brush);
            if (startShortTrade[0])
                Draw.ArrowDown(this, "LcSell" + CurrentBar, true, 0, High[0] + 2 * TickSize, brush);

            //Exit Markers
            if (ShowExits && endLongTrade[0])
                Draw.Text(this, "LcStopBuy" + CurrentBar, "x", 0, High[0], exitGreen);
            if (ShowExits && endShortTrade[0])
                Draw.Text(this, "LcStopSell" + CurrentBar, "x", 0, Low[0], exitRed);

            //Prediction Labels
            if (ShowBarPredictions && CurrentBar >= Bars.Count - MaxLabels)
            {
                double above = UseAtrOffset ? trueRange : (High[0] + Low[0]) / 2 * BarPredictionsOffset / 20;
                double below = UseAtrOffset ? trueRange : (High[0] + Low[0]) / 2 * BarPredictionsOffset / 30;
                double y = prediction[0] > 0 ? High[0] + above : Low[0] - below;
                Draw.Text(this, "LcPrediction" + CurrentBar, prediction[0].ToString("0"), 0, y, brush);
                RemoveDrawObject("LcPrediction" + (CurrentBar - MaxLabels));
            }

            //Bar Colors
            if (ShowBarColors)
            {
                BarBrushes[0] = BarBrush();
                CandleOutlineBrushes[0] = BarBrushes[0];
            }
        }

        private void PlayAlerts()
        {
            if (State != State.Realtime || !EnableSoundAlerts)
                return;

            if (startLongTrade[0])
                Alert("LcOpenLong", Priority.High, "Open Long", BuySoundFile, 0, Brushes.Black, Brushes.Lime);
            if (startShortTrade[0])
                Alert("LcOpenShort", Priority.High, "Open Short", SellSoundFile, 0, Brushes.Black, Brushes.Red);
            if (endLongTrade[0])
                Alert("LcCloseLong", Priority.Medium, "Close Long", ExitSoundFile, 0, Brushes.Black, Brushes.Gray);
            if (endShortTrade[0])
                Alert("LcCloseShort", Priority.Medium, "Close Short", ExitSoundFile, 0, Brushes.Black, Brushes.Gray);
        }

        private Brush PredictionBrush()
        {
            if (prediction[0] == 0)
                return neutral;
            int strength = UseConfidenceGradient ? (int)Math.Min(Math.Abs(prediction[0]), 9) : 9;
            return prediction[0] > 0 ? greens[strength] : reds[strength];
        }

        private Brush BarBrush()
        {
            if (BarColorScheme == LcBarColorScheme.Default)
                return prediction[0] > 0 ? barGreen : prediction[0] < 0 ? barRed : barNeutral;
            if (prediction[0] == 0)
                return solidNeutral;

            double compression = Math.Max((double)NeighborsCount / ColorCompression, 1);
            int index = (int)Math.Min(Math.Floor(Math.Abs(prediction[0]) / compression * 9 + 0.5), 9);
            return prediction[0] > 0 ? solidGreens[index] : solidReds[index];
        }

        private void CreateBrushes()
        {
            greens = new Brush[10];
            reds = new Brush[10];
            solidGreens = new Brush[10];
            solidReds = new Brush[10];
            for (int i = 0; i < 10; i++)
            {
                double fraction = (i + 1) / 10.0;
                greens[i] = MakeBrush(0, 153, 136, fraction);
                reds[i] = MakeBrush(204, 51, 17, fraction);
                solidGreens[i] = MakeBrush(255 - fraction * 255, 255 - fraction * 102, 255 - fraction * 119, 1);
                solidReds[i] = MakeBrush(255 - fraction * 51, 255 - fraction * 204, 255 - fraction * 238, 1);
            }

            double barOpacity = UseConfidenceGradient ? 0.5 : 0.7;
            double exitOpacity = UseConfidenceGradient ? 0.8 : 1;
            neutral = MakeBrush(120, 123, 134, 0.75);
            barGreen = MakeBrush(0, 153, 136, barOpacity);
            barRed = MakeBrush(204, 51, 17, barOpacity);
            barNeutral = MakeBrush(120, 123, 134, barOpacity);
            solidNeutral = MakeBrush(120, 123, 134, 1);
            kernelGreen = MakeBrush(0, 153, 136, 0.8);
            kernelRed = MakeBrush(204, 51, 17, 0.8);
            exitGreen = MakeBrush(0, 153, 136, exitOpacity);
            exitRed = MakeBrush(204, 51, 17, exitOpacity);
        }

        private static Brush MakeBrush(double red, double green, double blue, double opacity)
        {
            SolidColorBrush brush = new SolidColorBrush(Color.FromRgb((byte)red, (byte)green, (byte)blue));
            brush.Opacity = opacity;
            brush.Freeze();
            return brush;
        }

        //EMA, RMA
        private class PineMa
        {
            private readonly int length;
            private readonly double alpha;
            private double sum;
            private int count;

            public double Value = double.NaN;

            public PineMa(int length, double alpha)
            {
                this.length = length;
                this.alpha = alpha;
            }

            public double Update(double input)
            {
                if (double.IsNaN(input))
                    return Value;

                if (count < length)
                {
                    sum += input;
                    count++;
                    if (count == length)
                        Value = sum / length;
                }
                else
                {
                    Value = alpha * input + (1 - alpha) * Value;
                }
                return Value;
            }
        }

        //DMI, ADX
        private class PineDmi
        {
            private readonly int length;
            private readonly PineMa average;
            private double previousHigh, previousLow, previousClose;
            private double trSmooth, plusSmooth, minusSmooth;

            public PineDmi(int length)
            {
                this.length = length;
                average = new PineMa(length, 1.0 / length);
            }

            public double Update(double high, double low, double close)
            {
                double tr = Math.Max(high - low, Math.Max(Math.Abs(high - previousClose), Math.Abs(low - previousClose)));
                double up = high - previousHigh;
                double down = previousLow - low;
                trSmooth += tr - trSmooth / length;
                plusSmooth += (up > down ? Math.Max(up, 0) : 0) - plusSmooth / length;
                minusSmooth += (down > up ? Math.Max(down, 0) : 0) - minusSmooth / length;
                previousHigh = high;
                previousLow = low;
                previousClose = close;

                double plus = plusSmooth / trSmooth * 100;
                double minus = minusSmooth / trSmooth * 100;
                return average.Update(Math.Abs(plus - minus) / (plus + minus) * 100);
            }
        }

        private class Feature
        {
            private readonly LcFeatureType type;
            private readonly int paramA;
            private readonly PineMa first, second, smooth;
            private readonly PineDmi dmi;
            private readonly Queue<double> window = new Queue<double>();
            private double previousClose = double.NaN;
            private double minimum = double.MaxValue;
            private double maximum = double.MinValue;

            public readonly List<double> Values = new List<double>();

            public Feature(LcFeatureType type, int paramA, int paramB)
            {
                this.type = type;
                this.paramA = paramA;
                double alpha = type == LcFeatureType.RSI ? 1.0 / paramA : 2.0 / (paramA + 1);
                first = new PineMa(paramA, alpha);
                second = new PineMa(paramA, alpha);
                smooth = new PineMa(paramB, 2.0 / (paramB + 1));
                dmi = new PineDmi(paramA);
            }

            public void Update(double open, double high, double low, double close)
            {
                switch (type)
                {
                    case LcFeatureType.RSI: Values.Add(Rsi(close) / 100); break;
                    case LcFeatureType.WT: Values.Add(Normalize(WaveTrend((high + low + close) / 3))); break;
                    case LcFeatureType.CCI: Values.Add(Normalize(Cci(close))); break;
                    case LcFeatureType.ADX: Values.Add(dmi.Update(high, low, close) / 100); break;
                }
            }

            //RSI
            private double Rsi(double close)
            {
                double change = close - previousClose;
                previousClose = close;
                double up = first.Update(Math.Max(change, 0));
                double down = second.Update(Math.Max(-change, 0));
                return smooth.Update(down == 0 ? 100 : up == 0 ? 0 : 100 - 100 / (1 + up / down));
            }

            //WaveTrend
            private double WaveTrend(double hlc3)
            {
                double average = first.Update(hlc3);
                double deviation = second.Update(Math.Abs(hlc3 - average));
                double wt1 = smooth.Update((hlc3 - average) / (0.015 * deviation));
                return wt1 - WindowAverage(wt1, 4);
            }

            //CCI
            private double Cci(double close)
            {
                double average = WindowAverage(close, paramA);
                double deviation = 0;
                foreach (double value in window)
                    deviation += Math.Abs(value - average);
                return smooth.Update((close - average) / (0.015 * deviation / paramA));
            }

            private double WindowAverage(double value, int length)
            {
                if (double.IsNaN(value))
                    return double.NaN;

                window.Enqueue(value);
                if (window.Count > length)
                    window.Dequeue();
                if (window.Count < length)
                    return double.NaN;

                double sum = 0;
                foreach (double item in window)
                    sum += item;
                return sum / length;
            }

            private double Normalize(double value)
            {
                if (double.IsNaN(value))
                    return double.NaN;

                minimum = Math.Min(minimum, value);
                maximum = Math.Max(maximum, value);
                return (value - minimum) / Math.Max(maximum - minimum, 10e-10);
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
        [Range(2, int.MaxValue)]
        [Display(Name = "Max Bars Back", GroupName = "01 General Settings", Order = 3)]
        public int MaxBarsBack { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use Dynamic Exits", GroupName = "01 General Settings", Order = 4)]
        public bool UseDynamicExits { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Include Full History", GroupName = "01 General Settings", Order = 5)]
        public bool IncludeFullHistory { get; set; }

        [NinjaScriptProperty]
        [Range(2, 5)]
        [Display(Name = "Feature Count", GroupName = "02 Feature Engineering", Order = 1)]
        public int FeatureCount { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 1", GroupName = "02 Feature Engineering", Order = 2)]
        public LcFeatureType F1Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 1 Parameter A", GroupName = "02 Feature Engineering", Order = 3)]
        public int F1ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 1 Parameter B", GroupName = "02 Feature Engineering", Order = 4)]
        public int F1ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 2", GroupName = "02 Feature Engineering", Order = 5)]
        public LcFeatureType F2Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 2 Parameter A", GroupName = "02 Feature Engineering", Order = 6)]
        public int F2ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 2 Parameter B", GroupName = "02 Feature Engineering", Order = 7)]
        public int F2ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 3", GroupName = "02 Feature Engineering", Order = 8)]
        public LcFeatureType F3Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 3 Parameter A", GroupName = "02 Feature Engineering", Order = 9)]
        public int F3ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 3 Parameter B", GroupName = "02 Feature Engineering", Order = 10)]
        public int F3ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 4", GroupName = "02 Feature Engineering", Order = 11)]
        public LcFeatureType F4Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 4 Parameter A", GroupName = "02 Feature Engineering", Order = 12)]
        public int F4ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 4 Parameter B", GroupName = "02 Feature Engineering", Order = 13)]
        public int F4ParamB { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Feature 5", GroupName = "02 Feature Engineering", Order = 14)]
        public LcFeatureType F5Type { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "Feature 5 Parameter A", GroupName = "02 Feature Engineering", Order = 15)]
        public int F5ParamA { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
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
        [Range(1, int.MaxValue)]
        [Display(Name = "EMA Period", GroupName = "03 Filters", Order = 7)]
        public int EmaPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Use SMA Filter", GroupName = "03 Filters", Order = 8)]
        public bool UseSmaFilter { get; set; }

        [NinjaScriptProperty]
        [Range(1, int.MaxValue)]
        [Display(Name = "SMA Period", GroupName = "03 Filters", Order = 9)]
        public int SmaPeriod { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Trade with Kernel", GroupName = "04 Kernel Settings", Order = 1)]
        public bool UseKernelFilter { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Enhance Kernel Smoothing", GroupName = "04 Kernel Settings", Order = 2)]
        public bool UseKernelSmoothing { get; set; }

        [NinjaScriptProperty]
        [Range(3, int.MaxValue)]
        [Display(Name = "Lookback Window", GroupName = "04 Kernel Settings", Order = 3)]
        public int KernelLookback { get; set; }

        [NinjaScriptProperty]
        [Range(0.01, double.MaxValue)]
        [Display(Name = "Relative Weighting", GroupName = "04 Kernel Settings", Order = 4)]
        public double KernelRelativeWeight { get; set; }

        [NinjaScriptProperty]
        [Range(0, int.MaxValue)]
        [Display(Name = "Regression Level", GroupName = "04 Kernel Settings", Order = 5)]
        public int KernelRegressionLevel { get; set; }

        [NinjaScriptProperty]
        [Range(0, int.MaxValue)]
        [Display(Name = "Lag", GroupName = "04 Kernel Settings", Order = 6)]
        public int KernelLag { get; set; }

        [Display(Name = "Show Kernel Estimate", GroupName = "04 Kernel Settings", Order = 7)]
        public bool ShowKernelEstimate { get; set; }

        [Display(Name = "Show Default Exits", GroupName = "05 Display Settings", Order = 1)]
        public bool ShowExits { get; set; }

        [Display(Name = "Show Bar Colors", GroupName = "05 Display Settings", Order = 2)]
        public bool ShowBarColors { get; set; }

        [Display(Name = "Show Bar Prediction Values", GroupName = "05 Display Settings", Order = 3)]
        public bool ShowBarPredictions { get; set; }

        [Display(Name = "Use ATR Offset", GroupName = "05 Display Settings", Order = 4)]
        public bool UseAtrOffset { get; set; }

        [Range(0.0, double.MaxValue)]
        [Display(Name = "Bar Prediction Offset", GroupName = "05 Display Settings", Order = 5)]
        public double BarPredictionsOffset { get; set; }

        [Display(Name = "Use Confidence Gradient", GroupName = "05 Display Settings", Order = 6)]
        public bool UseConfidenceGradient { get; set; }

        [Display(Name = "Bar Color Scheme", GroupName = "05 Display Settings", Order = 7)]
        public LcBarColorScheme BarColorScheme { get; set; }

        [Range(1, 10)]
        [Display(Name = "Color Compression", GroupName = "05 Display Settings", Order = 8)]
        public int ColorCompression { get; set; }

        [Display(Name = "Enable Sound Alerts", GroupName = "06 Alerts", Order = 1)]
        public bool EnableSoundAlerts { get; set; }

        [Display(Name = "Buy Sound File", GroupName = "06 Alerts", Order = 2)]
        public string BuySoundFile { get; set; }

        [Display(Name = "Sell Sound File", GroupName = "06 Alerts", Order = 3)]
        public string SellSoundFile { get; set; }

        [Display(Name = "Exit Sound File", GroupName = "06 Alerts", Order = 4)]
        public string ExitSoundFile { get; set; }

        [Browsable(false)]
        [XmlIgnore]
        public Series<double> KernelEstimate
        {
            get { return Values[0]; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<double> Prediction
        {
            get { Update(); return prediction; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<int> Signal
        {
            get { Update(); return signal; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<bool> StartLongTrade
        {
            get { Update(); return startLongTrade; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<bool> EndLongTrade
        {
            get { Update(); return endLongTrade; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<bool> StartShortTrade
        {
            get { Update(); return startShortTrade; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<bool> EndShortTrade
        {
            get { Update(); return endShortTrade; }
        }

        [Browsable(false)]
        [XmlIgnore]
        public Series<double> BacktestStream
        {
            get { Update(); return backtestStream; }
        }

        #endregion
    }
}

#region NinjaScript generated code. Neither change nor remove.

namespace NinjaTrader.NinjaScript.Indicators
{
	public partial class Indicator : NinjaTrader.Gui.NinjaScript.IndicatorRenderBase
	{
		private LorentzianClassification[] cacheLorentzianClassification;
		public LorentzianClassification LorentzianClassification(LcPriceSource priceSource, int neighborsCount, int maxBarsBack, bool useDynamicExits, bool includeFullHistory, int featureCount, LcFeatureType f1Type, int f1ParamA, int f1ParamB, LcFeatureType f2Type, int f2ParamA, int f2ParamB, LcFeatureType f3Type, int f3ParamA, int f3ParamB, LcFeatureType f4Type, int f4ParamA, int f4ParamB, LcFeatureType f5Type, int f5ParamA, int f5ParamB, bool useVolatilityFilter, bool useRegimeFilter, double regimeThreshold, bool useAdxFilter, int adxThreshold, bool useEmaFilter, int emaPeriod, bool useSmaFilter, int smaPeriod, bool useKernelFilter, bool useKernelSmoothing, int kernelLookback, double kernelRelativeWeight, int kernelRegressionLevel, int kernelLag)
		{
			return LorentzianClassification(Input, priceSource, neighborsCount, maxBarsBack, useDynamicExits, includeFullHistory, featureCount, f1Type, f1ParamA, f1ParamB, f2Type, f2ParamA, f2ParamB, f3Type, f3ParamA, f3ParamB, f4Type, f4ParamA, f4ParamB, f5Type, f5ParamA, f5ParamB, useVolatilityFilter, useRegimeFilter, regimeThreshold, useAdxFilter, adxThreshold, useEmaFilter, emaPeriod, useSmaFilter, smaPeriod, useKernelFilter, useKernelSmoothing, kernelLookback, kernelRelativeWeight, kernelRegressionLevel, kernelLag);
		}

		public LorentzianClassification LorentzianClassification(ISeries<double> input, LcPriceSource priceSource, int neighborsCount, int maxBarsBack, bool useDynamicExits, bool includeFullHistory, int featureCount, LcFeatureType f1Type, int f1ParamA, int f1ParamB, LcFeatureType f2Type, int f2ParamA, int f2ParamB, LcFeatureType f3Type, int f3ParamA, int f3ParamB, LcFeatureType f4Type, int f4ParamA, int f4ParamB, LcFeatureType f5Type, int f5ParamA, int f5ParamB, bool useVolatilityFilter, bool useRegimeFilter, double regimeThreshold, bool useAdxFilter, int adxThreshold, bool useEmaFilter, int emaPeriod, bool useSmaFilter, int smaPeriod, bool useKernelFilter, bool useKernelSmoothing, int kernelLookback, double kernelRelativeWeight, int kernelRegressionLevel, int kernelLag)
		{
			if (cacheLorentzianClassification != null)
				for (int idx = 0; idx < cacheLorentzianClassification.Length; idx++)
					if (cacheLorentzianClassification[idx] != null && cacheLorentzianClassification[idx].PriceSource == priceSource && cacheLorentzianClassification[idx].NeighborsCount == neighborsCount && cacheLorentzianClassification[idx].MaxBarsBack == maxBarsBack && cacheLorentzianClassification[idx].UseDynamicExits == useDynamicExits && cacheLorentzianClassification[idx].IncludeFullHistory == includeFullHistory && cacheLorentzianClassification[idx].FeatureCount == featureCount && cacheLorentzianClassification[idx].F1Type == f1Type && cacheLorentzianClassification[idx].F1ParamA == f1ParamA && cacheLorentzianClassification[idx].F1ParamB == f1ParamB && cacheLorentzianClassification[idx].F2Type == f2Type && cacheLorentzianClassification[idx].F2ParamA == f2ParamA && cacheLorentzianClassification[idx].F2ParamB == f2ParamB && cacheLorentzianClassification[idx].F3Type == f3Type && cacheLorentzianClassification[idx].F3ParamA == f3ParamA && cacheLorentzianClassification[idx].F3ParamB == f3ParamB && cacheLorentzianClassification[idx].F4Type == f4Type && cacheLorentzianClassification[idx].F4ParamA == f4ParamA && cacheLorentzianClassification[idx].F4ParamB == f4ParamB && cacheLorentzianClassification[idx].F5Type == f5Type && cacheLorentzianClassification[idx].F5ParamA == f5ParamA && cacheLorentzianClassification[idx].F5ParamB == f5ParamB && cacheLorentzianClassification[idx].UseVolatilityFilter == useVolatilityFilter && cacheLorentzianClassification[idx].UseRegimeFilter == useRegimeFilter && cacheLorentzianClassification[idx].RegimeThreshold == regimeThreshold && cacheLorentzianClassification[idx].UseAdxFilter == useAdxFilter && cacheLorentzianClassification[idx].AdxThreshold == adxThreshold && cacheLorentzianClassification[idx].UseEmaFilter == useEmaFilter && cacheLorentzianClassification[idx].EmaPeriod == emaPeriod && cacheLorentzianClassification[idx].UseSmaFilter == useSmaFilter && cacheLorentzianClassification[idx].SmaPeriod == smaPeriod && cacheLorentzianClassification[idx].UseKernelFilter == useKernelFilter && cacheLorentzianClassification[idx].UseKernelSmoothing == useKernelSmoothing && cacheLorentzianClassification[idx].KernelLookback == kernelLookback && cacheLorentzianClassification[idx].KernelRelativeWeight == kernelRelativeWeight && cacheLorentzianClassification[idx].KernelRegressionLevel == kernelRegressionLevel && cacheLorentzianClassification[idx].KernelLag == kernelLag && cacheLorentzianClassification[idx].EqualsInput(input))
						return cacheLorentzianClassification[idx];
			return CacheIndicator<LorentzianClassification>(new LorentzianClassification(){ PriceSource = priceSource, NeighborsCount = neighborsCount, MaxBarsBack = maxBarsBack, UseDynamicExits = useDynamicExits, IncludeFullHistory = includeFullHistory, FeatureCount = featureCount, F1Type = f1Type, F1ParamA = f1ParamA, F1ParamB = f1ParamB, F2Type = f2Type, F2ParamA = f2ParamA, F2ParamB = f2ParamB, F3Type = f3Type, F3ParamA = f3ParamA, F3ParamB = f3ParamB, F4Type = f4Type, F4ParamA = f4ParamA, F4ParamB = f4ParamB, F5Type = f5Type, F5ParamA = f5ParamA, F5ParamB = f5ParamB, UseVolatilityFilter = useVolatilityFilter, UseRegimeFilter = useRegimeFilter, RegimeThreshold = regimeThreshold, UseAdxFilter = useAdxFilter, AdxThreshold = adxThreshold, UseEmaFilter = useEmaFilter, EmaPeriod = emaPeriod, UseSmaFilter = useSmaFilter, SmaPeriod = smaPeriod, UseKernelFilter = useKernelFilter, UseKernelSmoothing = useKernelSmoothing, KernelLookback = kernelLookback, KernelRelativeWeight = kernelRelativeWeight, KernelRegressionLevel = kernelRegressionLevel, KernelLag = kernelLag }, input, ref cacheLorentzianClassification);
		}
	}
}

namespace NinjaTrader.NinjaScript.MarketAnalyzerColumns
{
	public partial class MarketAnalyzerColumn : MarketAnalyzerColumnBase
	{
		public Indicators.LorentzianClassification LorentzianClassification(LcPriceSource priceSource, int neighborsCount, int maxBarsBack, bool useDynamicExits, bool includeFullHistory, int featureCount, LcFeatureType f1Type, int f1ParamA, int f1ParamB, LcFeatureType f2Type, int f2ParamA, int f2ParamB, LcFeatureType f3Type, int f3ParamA, int f3ParamB, LcFeatureType f4Type, int f4ParamA, int f4ParamB, LcFeatureType f5Type, int f5ParamA, int f5ParamB, bool useVolatilityFilter, bool useRegimeFilter, double regimeThreshold, bool useAdxFilter, int adxThreshold, bool useEmaFilter, int emaPeriod, bool useSmaFilter, int smaPeriod, bool useKernelFilter, bool useKernelSmoothing, int kernelLookback, double kernelRelativeWeight, int kernelRegressionLevel, int kernelLag)
		{
			return indicator.LorentzianClassification(Input, priceSource, neighborsCount, maxBarsBack, useDynamicExits, includeFullHistory, featureCount, f1Type, f1ParamA, f1ParamB, f2Type, f2ParamA, f2ParamB, f3Type, f3ParamA, f3ParamB, f4Type, f4ParamA, f4ParamB, f5Type, f5ParamA, f5ParamB, useVolatilityFilter, useRegimeFilter, regimeThreshold, useAdxFilter, adxThreshold, useEmaFilter, emaPeriod, useSmaFilter, smaPeriod, useKernelFilter, useKernelSmoothing, kernelLookback, kernelRelativeWeight, kernelRegressionLevel, kernelLag);
		}

		public Indicators.LorentzianClassification LorentzianClassification(ISeries<double> input , LcPriceSource priceSource, int neighborsCount, int maxBarsBack, bool useDynamicExits, bool includeFullHistory, int featureCount, LcFeatureType f1Type, int f1ParamA, int f1ParamB, LcFeatureType f2Type, int f2ParamA, int f2ParamB, LcFeatureType f3Type, int f3ParamA, int f3ParamB, LcFeatureType f4Type, int f4ParamA, int f4ParamB, LcFeatureType f5Type, int f5ParamA, int f5ParamB, bool useVolatilityFilter, bool useRegimeFilter, double regimeThreshold, bool useAdxFilter, int adxThreshold, bool useEmaFilter, int emaPeriod, bool useSmaFilter, int smaPeriod, bool useKernelFilter, bool useKernelSmoothing, int kernelLookback, double kernelRelativeWeight, int kernelRegressionLevel, int kernelLag)
		{
			return indicator.LorentzianClassification(input, priceSource, neighborsCount, maxBarsBack, useDynamicExits, includeFullHistory, featureCount, f1Type, f1ParamA, f1ParamB, f2Type, f2ParamA, f2ParamB, f3Type, f3ParamA, f3ParamB, f4Type, f4ParamA, f4ParamB, f5Type, f5ParamA, f5ParamB, useVolatilityFilter, useRegimeFilter, regimeThreshold, useAdxFilter, adxThreshold, useEmaFilter, emaPeriod, useSmaFilter, smaPeriod, useKernelFilter, useKernelSmoothing, kernelLookback, kernelRelativeWeight, kernelRegressionLevel, kernelLag);
		}
	}
}

namespace NinjaTrader.NinjaScript.Strategies
{
	public partial class Strategy : NinjaTrader.Gui.NinjaScript.StrategyRenderBase
	{
		public Indicators.LorentzianClassification LorentzianClassification(LcPriceSource priceSource, int neighborsCount, int maxBarsBack, bool useDynamicExits, bool includeFullHistory, int featureCount, LcFeatureType f1Type, int f1ParamA, int f1ParamB, LcFeatureType f2Type, int f2ParamA, int f2ParamB, LcFeatureType f3Type, int f3ParamA, int f3ParamB, LcFeatureType f4Type, int f4ParamA, int f4ParamB, LcFeatureType f5Type, int f5ParamA, int f5ParamB, bool useVolatilityFilter, bool useRegimeFilter, double regimeThreshold, bool useAdxFilter, int adxThreshold, bool useEmaFilter, int emaPeriod, bool useSmaFilter, int smaPeriod, bool useKernelFilter, bool useKernelSmoothing, int kernelLookback, double kernelRelativeWeight, int kernelRegressionLevel, int kernelLag)
		{
			return indicator.LorentzianClassification(Input, priceSource, neighborsCount, maxBarsBack, useDynamicExits, includeFullHistory, featureCount, f1Type, f1ParamA, f1ParamB, f2Type, f2ParamA, f2ParamB, f3Type, f3ParamA, f3ParamB, f4Type, f4ParamA, f4ParamB, f5Type, f5ParamA, f5ParamB, useVolatilityFilter, useRegimeFilter, regimeThreshold, useAdxFilter, adxThreshold, useEmaFilter, emaPeriod, useSmaFilter, smaPeriod, useKernelFilter, useKernelSmoothing, kernelLookback, kernelRelativeWeight, kernelRegressionLevel, kernelLag);
		}

		public Indicators.LorentzianClassification LorentzianClassification(ISeries<double> input , LcPriceSource priceSource, int neighborsCount, int maxBarsBack, bool useDynamicExits, bool includeFullHistory, int featureCount, LcFeatureType f1Type, int f1ParamA, int f1ParamB, LcFeatureType f2Type, int f2ParamA, int f2ParamB, LcFeatureType f3Type, int f3ParamA, int f3ParamB, LcFeatureType f4Type, int f4ParamA, int f4ParamB, LcFeatureType f5Type, int f5ParamA, int f5ParamB, bool useVolatilityFilter, bool useRegimeFilter, double regimeThreshold, bool useAdxFilter, int adxThreshold, bool useEmaFilter, int emaPeriod, bool useSmaFilter, int smaPeriod, bool useKernelFilter, bool useKernelSmoothing, int kernelLookback, double kernelRelativeWeight, int kernelRegressionLevel, int kernelLag)
		{
			return indicator.LorentzianClassification(input, priceSource, neighborsCount, maxBarsBack, useDynamicExits, includeFullHistory, featureCount, f1Type, f1ParamA, f1ParamB, f2Type, f2ParamA, f2ParamB, f3Type, f3ParamA, f3ParamB, f4Type, f4ParamA, f4ParamB, f5Type, f5ParamA, f5ParamB, useVolatilityFilter, useRegimeFilter, regimeThreshold, useAdxFilter, adxThreshold, useEmaFilter, emaPeriod, useSmaFilter, smaPeriod, useKernelFilter, useKernelSmoothing, kernelLookback, kernelRelativeWeight, kernelRegressionLevel, kernelLag);
		}
	}
}

#endregion
