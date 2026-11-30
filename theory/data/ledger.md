# Archived option examples

Sample 2026-11-25 20:30:00 UTC (15:30 ET). Alpaca OPRA options and SIP stock
midpoints. Sample age is measured from each exchange quote timestamp to the sample label.
Every price and vendor Greek in the CSV is from that minute. Stock trades use the SIP
mid as a proxy because the archive records no stock bid/ask or depth. Natural option cash
uses ask for buys and bid for sales, subject to the displayed size; it is not a fill.
Dollar amounts are per package of 100-share contracts, before fees, carry, borrow and
dividends. Max loss is an unsigned loss. Cash received is positive. Greeks are signed
delta shares, gamma shares/$, theta $/calendar day, vega $/IV point and rho $/rate point.
SOFI's 25-delta wings are outside the archived slice: do not extrapolate.

Physical log returns are N(mu,s²) over the stated calendar-day horizon. Each scenario uses
the factors in FORECAST times the horizon ATM volatility, the mean of the nearest-strike
archived call and put IVs times sqrt(DTE/365). These are assumptions, not estimated signals.
For time spreads, the residual call is marked at zero carry using the same-strike forward
call IV, conditional on that IV holding at the front expiry. Single-expiry charts use exact
intrinsic payoffs. A wheel cycle requires a future quote: its second phase is explicitly
conditional, and entry Greeks for each phase are separate. The archive does not establish
future fills, OI, volume, fees, dividends, borrow availability, GP signals or IV percentile.
Preferred strike, tenor and premium screens are discussed per entry; the two specified SPY
expiries are retained even for short-tenor examples.

Parity uses K + call bid − put ask through K + call ask − put bid. Check both spot (zero
carry) and the ATM synthetic forward midpoint (a unit-discount diagnostic). American
exercise, dividends, financing and asynchronous quotes can move these intervals. An
out-of-band result is reported as observed, not repaired or treated as executable arbitrage.
IV bands invert the **bid and ask independently** at zero carry, so their levels can
differ from the vendor IV. Straddle mid is an approximate absolute move about the listed
ATM strike. RR25 interpolates IV linearly between adjacent strikes in absolute delta
separately on each side; sign is call minus put. No extrapolation.

Realized volatility uses sqrt(252 × mean(squared log close returns)) through the previous
completed session. The stress grid is per one SPY bull put spread at entry, constant tenor,
each leg's zero-carry mid-implied IV shifted in parallel. It adds the zero-carry BSM mark change
to the observed entry P/L at midpoint. The walk is a hypothetical penny-limit sequence.
The sizing examples may yield zero affordable contracts. Do not round up.

## Surface and market checks

### SPY

SIP mid 715.685 at 2026-11-25 20:29:56.805911848+00:00. ATM forward IV 20.843%.

Under the constant-background event model, the inferred jump variance is 0.000762; this does not identify an event.

**2026-12-31 · 36 DTE · ATM 716**

- Archived ATM call / put IV 21.48% / 23.76%; mean 22.62%. Total variance 0.005047; one-sigma dollar move 50.842.
- ATM straddle bid / mid / ask 40.390 / 40.520 / 40.650; mid 5.662% of spot.
- ATM bid/ask IV bands (decimals): call [0.2291459665, 0.2302616942]; put [0.2212802774, 0.2230653692].
- ATM straddle gamma 1.560 shares/$ and daily theta -56.20 imply a delta-hedged one-day breakeven move of 8.488 dollars.
- RR25 (vol points): -10.750. Brackets below (strike, signed delta, IV); weight applies to second bracket.
  - Call {"available": true, "brackets": [[746.0, 0.2573, 0.1766], [747.0, 0.248, 0.1754]], "second_weight": 0.7849462366, "strike": 746.7849462366, "iv": 0.1756580645}
  - Put {"available": true, "brackets": [[679.0, -0.2488, 0.2835], [680.0, -0.2533, 0.2822]], "second_weight": 0.2666666667, "strike": 679.2666666667, "iv": 0.2831533333}
- Of 34 checked strike pairs, 22 exclude zero-carry spot and 0 exclude the ATM synthetic forward 716.360. Fitting both prepaid forward and discount factor across strikes needs a minimum extra spread tolerance of $0.0000/share. Intervals in ledger.json.

**2027-01-29 · 65 DTE · ATM 716**

- Archived ATM call / put IV 21.01% / 22.68%; mean 21.84%. Total variance 0.008498; one-sigma dollar move 65.976.
- ATM straddle bid / mid / ask 52.420 / 52.575 / 52.730; mid 7.346% of spot.
- ATM bid/ask IV bands (decimals): call [0.23024801, 0.2317434018]; put [0.2048712284, 0.2059509682].
- ATM straddle gamma 1.200 shares/$ and daily theta -40.37 imply a delta-hedged one-day breakeven move of 8.203 dollars.
- RR25 (vol points): -10.368. Brackets below (strike, signed delta, IV); weight applies to second bracket.
  - Call {"available": true, "brackets": [[757.0, 0.2569, 0.1686], [758.0, 0.2497, 0.1678]], "second_weight": 0.9583333333, "strike": 757.9583333333, "iv": 0.1678333333}
  - Put {"available": true, "brackets": [[671.0, -0.248, 0.2721], [672.0, -0.2514, 0.2711]], "second_weight": 0.5882352941, "strike": 671.5882352941, "iv": 0.2715117647}
- Of 21 checked strike pairs, 20 exclude zero-carry spot and 5 exclude the ATM synthetic forward 718.765. Fitting both prepaid forward and discount factor across strikes needs a minimum extra spread tolerance of $0.2150/share. Intervals in ledger.json.

**Front OTM wing IV bands and contract Greeks**

| Strike | Side | Bid IV | Vendor IV | Ask IV | Call Δ / Γ / Θ / ν | Put Δ / Γ / Θ / ν |
|---:|---|---:|---:|---:|---:|---:|
| 645 | put | 31.94% | 32.80% | 32.06% | 88.56 / 0.29 / -24.09 / 43.45 | -13.62 / 0.30 / -21.22 / 49.07 |
| 650 | put | 31.23% | 32.11% | 31.35% | 87.26 / 0.32 / -25.12 / 46.88 | -14.86 / 0.32 / -21.97 / 52.06 |
| 660 | put | 29.88% | 30.80% | 29.98% | 84.29 / 0.38 / -27.05 / 54.03 | -17.75 / 0.38 / -23.52 / 58.45 |
| 670 | put | 28.52% | 29.51% | 28.62% | 79.85 / 0.45 / -30.34 / 63.19 | -21.21 / 0.44 / -24.92 / 65.15 |
| 680 | put | 27.15% | 28.22% | 27.26% | 76.35 / 0.53 / -30.42 / 69.29 | -25.33 / 0.50 / -26.06 / 71.90 |
| 690 | put | 25.79% | 26.95% | 25.89% | 71.20 / 0.62 / -31.52 / 76.67 | -30.19 / 0.58 / -26.80 / 78.36 |
| 700 | put | 24.40% | 25.70% | 24.52% | 65.12 / 0.70 / -31.97 / 83.13 | -35.87 / 0.65 / -26.96 / 83.97 |
| 710 | put | 23.01% | 24.48% | 23.12% | 58.04 / 0.78 / -31.58 / 87.82 | -42.40 / 0.71 / -26.36 / 88.02 |
| 716 | call | 22.91% | 21.48% | 23.03% | 53.33 / 0.82 / -30.66 / 89.34 | -46.72 / 0.74 / -25.54 / 89.35 |
| 720 | call | 22.31% | 20.96% | 22.42% | 49.97 / 0.85 / -29.88 / 89.65 | -49.75 / 0.76 / -24.81 / 89.65 |
| 730 | call | 20.82% | 19.68% | 20.93% | 40.98 / 0.88 / -26.99 / 87.35 | -57.72 / 0.78 / -22.24 / 87.97 |
| 740 | call | 19.37% | 18.40% | 19.47% | 31.44 / 0.86 / -22.79 / 79.76 | -65.93 / 0.77 / -18.71 / 82.40 |
| 750 | call | 18.01% | 17.19% | 18.10% | 22.07 / 0.77 / -17.62 / 66.65 | -73.50 / 0.70 / -14.93 / 73.61 |
| 760 | call | 16.86% | 16.18% | 16.98% | 13.97 / 0.61 / -12.31 / 49.94 | -80.37 / 0.61 / -10.57 / 62.21 |
| 770 | call | 16.07% | 15.49% | 16.19% | 8.06 / 0.43 / -7.86 / 33.61 | -84.80 / 0.50 / -7.93 / 52.85 |
| 780 | call | 15.59% | 15.13% | 15.78% | 4.39 / 0.27 / -4.73 / 20.87 | -86.67 / 0.42 / -7.73 / 48.35 |
| 785 | call | 15.54% | 15.10% | 15.73% | 3.25 / 0.21 / -3.68 / 16.34 | -87.48 / 0.39 / -7.57 / 46.31 |

- SPY261231C00716000: 20.39 × 20.49, size 45 × 80, mid 20.440, spread 0.49%, microprice 20.4260.
- SPY261231C00787000: 0.36 × 0.38, size 276 × 276, mid 0.370, spread 5.41%, microprice 0.3700.

### SOFI

SIP mid 13.085 at 2026-11-25 20:29:56.090288589+00:00. ATM forward IV 56.262%.

Under the constant-background event model, the inferred jump variance is 0.004492; this does not identify an event.

**2026-12-24 · 29 DTE · ATM 13**

- Archived ATM call / put IV 60.69% / 61.47%; mean 61.08%. Total variance 0.029642; one-sigma dollar move 2.253.
- ATM straddle bid / mid / ask 1.750 / 1.790 / 1.830; mid 13.680% of spot.
- ATM bid/ask IV bands (decimals): call [0.6122671105, 0.6328152002]; put [0.5814526695, 0.6156914966].
- ATM straddle gamma 35.030 shares/$ and daily theta -3.06 imply a delta-hedged one-day breakeven move of 0.418 dollars.
- RR25 (vol points): unavailable (no bracket). Brackets below (strike, signed delta, IV); weight applies to second bracket.
  - Call {"available": false, "absolute_delta_range": [0.375, 0.7213]}
  - Put {"available": false, "absolute_delta_range": [0.2801, 0.6217]}
- Of 5 checked strike pairs, 1 exclude zero-carry spot and 0 exclude the ATM synthetic forward 13.120. Fitting both prepaid forward and discount factor across strikes needs a minimum extra spread tolerance of $0.0000/share. Intervals in ledger.json.

**2027-01-15 · 51 DTE · ATM 13**

- Archived ATM call / put IV 59.20% / 58.90%; mean 59.05%. Total variance 0.048721; one-sigma dollar move 2.888.
- ATM straddle bid / mid / ask 2.260 / 2.290 / 2.320; mid 17.501% of spot.
- ATM bid/ask IV bands (decimals): call [0.6012830045, 0.6219923871]; put [0.5624752634, 0.5728212482].
- ATM straddle gamma 27.230 shares/$ and daily theta -2.23 imply a delta-hedged one-day breakeven move of 0.405 dollars.
- RR25 (vol points): unavailable (no bracket). Brackets below (strike, signed delta, IV); weight applies to second bracket.
  - Call {"available": false, "absolute_delta_range": [0.4266, 0.6964]}
  - Put {"available": false, "absolute_delta_range": [0.303, 0.5734]}
- Of 3 checked strike pairs, 3 exclude zero-carry spot and 0 exclude the ATM synthetic forward 13.170. Fitting both prepaid forward and discount factor across strikes needs a minimum extra spread tolerance of $0.0000/share. Intervals in ledger.json.

**Front OTM wing IV bands and contract Greeks**

| Strike | Side | Bid IV | Vendor IV | Ask IV | Call Δ / Γ / Θ / ν | Put Δ / Γ / Θ / ν |
|---:|---|---:|---:|---:|---:|---:|
| 12 | put | 63.17% | 65.14% | 64.77% | 72.13 / 14.12 / -1.46 / 1.24 | -28.01 / 14.01 / -1.35 / 1.24 |
| 12.5 | put | 59.94% | 63.11% | 63.55% | 64.33 / 16.10 / -1.57 / 1.38 | -35.71 / 16.02 / -1.44 / 1.38 |
| 13 | put | 58.15% | 61.47% | 61.57% | 55.75 / 17.63 / -1.59 / 1.46 | -44.24 / 17.40 / -1.47 / 1.46 |
| 13.5 | call | 57.71% | 58.78% | 62.49% | 46.65 / 18.33 / -1.55 / 1.47 | -53.09 / 17.86 / -1.44 / 1.47 |
| 14 | call | 57.36% | 56.94% | 58.79% | 37.50 / 18.05 / -1.42 / 1.40 | -62.17 / 17.77 / -1.30 / 1.40 |

- SOFI261224C00013000: 0.94 × 0.97, size 147 × 25, mid 0.955, spread 3.14%, microprice 0.9656.
- SOFI261224C00014000: 0.49 × 0.51, size 81 × 30, mid 0.500, spread 4.00%, microprice 0.5046.

## Risk and execution

SPY realized volatility through 2026-11-24: **31.44%** (20 sessions) and **19.99%** (60). Source: AlpacaDataProvider.get_stock_bars, SIP, raw daily closes, SPY.

The GP scenario assigns 76.83% probability to a rally; 10th / 50th / 90th percentile spots are 695.08 / 744.20 / 796.79.
The edge-filtered call's forecast expiry value is 36.232; maximum debit after a $0.25/share reserve is 35.982.

**Kelly.** One GP-selected bull call spread risks $2,013.00. Exact Kelly is 38.72%, quarter Kelly 9.68%. A 2% loss cap on $50,000 admits **0** spreads.

**Instantaneous stress P/L (USD), one bull put spread**

| Spot move | −5 IV points | Flat IV | +15 IV points |
|---:|---:|---:|---:|
| -20% | -2,619.18 | -2,583.83 | -2,323.14 |
| -15% | -2,518.29 | -2,385.04 | -1,949.34 |
| -10% | -2,062.93 | -1,838.75 | -1,409.58 |
| +0% | 89.47 | -11.50 | -195.05 |
| +10% | 938.77 | 872.62 | 600.29 |
| +20% | 970.14 | 968.36 | 893.93 |

**Short strangle expiry tail losses (USD), μ = 0**

| Horizon log SD | 95% VaR | 95% expected shortfall | Lots on $2,500 |
|---:|---:|---:|---:|
| 0.0533 | 2,190.34 | 3,784.77 | 0 |
| 0.0710 | 4,696.78 | 6,873.50 | 0 |
| 0.1066 | 9,776.50 | 13,278.39 | 0 |

**Execution walk.** Bull put credit: midpoint 9.815, natural 9.70, walk floor 9.70. Illustrative limits at 30-second intervals: 9.82 → 9.81 → 9.80 → 9.79. The 3% loss cap on $50,000 allows 0 spreads; this walk is for pricing illustration only. No trade or fill was observed.

## Strategy ledger

### Long call

Source: chapters/direction.tex:74. SPY 36 days. 

- buy 1 SPY261231C00720000 at 18.08 (mid 18.030, Δ 0.4997).

Option cash, natural / mid: -1,808.00 / -1,803.00. Including shares: -1,808.00 / -1,803.00. Spread drag 5.00. Max profit / loss: unbounded / 1,808.00. Breakevens: 738.0800.

Net Greeks: {"delta": 49.97, "gamma": 0.85, "theta": -29.88, "vega": 89.65, "rho": 33.49}. Physical μ 0.046175, s 0.071039, mean spot 751.4005, E[P/L] 2,211.80.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-1808.00)(720.000000,-1808.00)(738.080000,0.00)(824.000000,8592.00)}
```

### Long put

Source: chapters/direction.tex:119. SPY 36 days. 

- buy 1 SPY261231P00715000 at 19.77 (mid 19.695, Δ -0.4598).

Option cash, natural / mid: -1,977.00 / -1,969.50. Including shares: -1,977.00 / -1,969.50. Spread drag 7.50. Max profit / loss: 69,523.00 / 1,977.00. Breakevens: 695.2300.

Net Greeks: {"delta": -45.98, "gamma": 0.74, "theta": -25.7, "vega": 89.19, "rho": -34.39}. Physical μ -0.046175, s 0.071039, mean spot 685.1159, E[P/L] 1,848.41.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,8723.00)(695.230000,-0.00)(715.000000,-1977.00)(824.000000,-1977.00)}
```

### Stock plus long call

Source: chapters/direction.tex:166. SOFI 51 days. 51 DTE. Highest listed strike (14) is below 1.10 times spot; 0.4266 delta exceeds the 0.40 ceiling and the ask exceeds 2% of spot.

- Stock +100 shares at 13.085.
- buy 1 SOFI270115C00014000 at 0.78 (mid 0.770, Δ 0.4266).

Option cash, natural / mid: -78.00 / -77.00. Including shares: -1,386.50 / -1,385.50. Spread drag 1.00. Max profit / loss: unbounded / 1,386.50. Breakevens: 13.8650.

Net Greeks: {"delta": 142.66, "gamma": 14.16, "theta": -1.12, "vega": 1.92, "rho": 0.67}. Physical μ 0.121401, s 0.231765, mean spot 15.1761, E[P/L] 332.53.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,-286.50)(13.865000,-0.00)(14.000000,13.50)(16.000000,413.50)}
```

### Protective call

Source: chapters/direction.tex:213. SOFI 29 days. Highest listed call; delta 0.375 exceeds the preferred 0.35 ceiling.

- Stock -100 shares at 13.085.
- buy 1 SOFI261224C00014000 at 0.51 (mid 0.500, Δ 0.3750).

Option cash, natural / mid: -51.00 / -50.00. Including shares: 1,257.50 / 1,258.50. Spread drag 1.00. Max profit / loss: 1,257.50 / 142.50. Breakevens: 12.5750.

Net Greeks: {"delta": -62.5, "gamma": 18.05, "theta": -1.42, "vega": 1.4, "rho": 0.35}. Physical μ -0.068867, s 0.189384, mean spot 12.4352, E[P/L] 54.28.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,157.50)(12.575000,-0.00)(14.000000,-142.50)(16.000000,-142.50)}
```

### Long straddle

Source: chapters/volatility.tex:89. SPY 36 days. 

- buy 1 SPY261231C00716000 at 20.49 (mid 20.440, Δ 0.5333).
- buy 1 SPY261231P00716000 at 20.16 (mid 20.080, Δ -0.4672).

Option cash, natural / mid: -4,065.00 / -4,052.00. Including shares: -4,065.00 / -4,052.00. Spread drag 13.00. Max profit / loss: unbounded / 4,065.00. Breakevens: 675.3500, 756.6500.

Net Greeks: {"delta": 6.61, "gamma": 1.56, "theta": -56.2, "vega": 178.69, "rho": 0.67}. Physical μ 0.000000, s 0.095903, mean spot 718.9838, E[P/L] 1,428.25.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,6735.00)(675.350000,-0.00)(716.000000,-4065.00)(756.650000,-0.00)(824.000000,6735.00)}
```

### Short straddle

Source: chapters/volatility.tex:137. SPY 36 days. 36 DTE exceeds the preferred 7–30 DTE.

- sell 1 SPY261231C00716000 at 20.39 (mid 20.440, Δ 0.5333).
- sell 1 SPY261231P00716000 at 20.00 (mid 20.080, Δ -0.4672).

Option cash, natural / mid: 4,039.00 / 4,052.00. Including shares: 4,039.00 / 4,052.00. Spread drag 13.00. Max profit / loss: 4,039.00 / unbounded. Breakevens: 675.6100, 756.3900.

Net Greeks: {"delta": -6.61, "gamma": -1.56, "theta": 56.2, "vega": -178.69, "rho": -0.67}. Physical μ 0.000000, s 0.051148, mean spot 716.6218, E[P/L] 1,115.61.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-6761.00)(675.610000,0.00)(716.000000,4039.00)(756.390000,0.00)(824.000000,-6761.00)}
```

### Long strangle

Source: chapters/volatility.tex:180. SPY 36 days. 

- buy 1 SPY261231P00673000 at 8.87 (mid 8.835, Δ -0.2237).
- buy 1 SPY261231C00750000 at 4.80 (mid 4.770, Δ 0.2207).

Option cash, natural / mid: -1,367.00 / -1,360.50. Including shares: -1,367.00 / -1,360.50. Spread drag 6.50. Max profit / loss: unbounded / 1,367.00. Breakevens: 659.3300, 763.6700.

Net Greeks: {"delta": -0.3, "gamma": 1.23, "theta": -42.92, "vega": 133.83, "rho": -1.56}. Physical μ 0.000000, s 0.095903, mean spot 718.9838, E[P/L] 1,129.22.
Adjacent strike widths: 77. Absolute net premium / lowest width: 17.75%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,5133.00)(659.330000,-0.00)(673.000000,-1367.00)(750.000000,-1367.00)(763.670000,-0.00)(824.000000,6033.00)}
```

### Short strangle

Source: chapters/volatility.tex:230. SPY 36 days. 

- sell 1 SPY261231P00667000 at 7.86 (mid 7.900, Δ -0.2010).
- sell 1 SPY261231C00752000 at 4.20 (mid 4.235, Δ 0.2031).

Option cash, natural / mid: 1,206.00 / 1,213.50. Including shares: 1,206.00 / 1,213.50. Spread drag 7.50. Max profit / loss: 1,206.00 / unbounded. Breakevens: 654.9400, 764.0600.

Net Greeks: {"delta": -0.21, "gamma": -1.16, "theta": 41.05, "vega": -126.61, "rho": 1.05}. Physical μ 0.000000, s 0.051148, mean spot 716.6218, E[P/L] 728.42.
Adjacent strike widths: 85. Absolute net premium / lowest width: 14.19%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-4694.00)(654.940000,0.00)(667.000000,1206.00)(752.000000,1206.00)(764.060000,0.00)(824.000000,-5994.00)}
```

### Covered call

Source: chapters/decay.tex:80. SOFI 29 days. Highest listed call; delta 0.375 exceeds the preferred 0.35 ceiling.

- Stock +100 shares at 13.085.
- sell 1 SOFI261224C00014000 at 0.49 (mid 0.500, Δ 0.3750).

Option cash, natural / mid: 49.00 / 50.00. Including shares: -1,259.50 / -1,258.50. Spread drag 1.00. Max profit / loss: 140.50 / 1,259.50. Breakevens: 12.5950.

Net Greeks: {"delta": 62.5, "gamma": -18.05, "theta": 1.42, "vega": -1.4, "rho": -0.35}. Physical μ 0.025825, s 0.129126, mean spot 13.5397, E[P/L] 44.24.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,-159.50)(12.595000,-0.00)(14.000000,140.50)(16.000000,140.50)}
```

### Cash-secured put

Source: chapters/decay.tex:135. SOFI 29 days. Bid exceeds the preferred 3% spot credit.

- sell 1 SOFI261224P00012000 at 0.45 (mid 0.460, Δ -0.2801).

Option cash, natural / mid: 45.00 / 46.00. Including shares: 45.00 / 46.00. Spread drag 1.00. Max profit / loss: 45.00 / 1,155.00. Breakevens: 11.5500.

Net Greeks: {"delta": 28.01, "gamma": -14.01, "theta": 1.35, "vega": -1.24, "rho": 0.33}. Physical μ 0.034434, s 0.129126, mean spot 13.6568, E[P/L] 31.29.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,-55.00)(11.550000,0.00)(12.000000,45.00)(16.000000,45.00)}
```

### Wheel (assigned branch)

Source: chapters/decay.tex:207. SOFI 29 days. Conditional proxy only. Sell the observed 29-day put; assume assignment at its strike, then a recovery to the sampled spot and an identical fresh 29-day call market. The printed call symbol identifies the historical proxy, not a future order. No second fill, future quote, assignment or unconditional cycle EV is observed.

- Phase 1 sell 1 SOFI261224P00012000 at 0.45; unassigned P/L 45.00. Phase 1 Greeks {"delta": 28.01, "gamma": -14.01, "theta": 1.35, "vega": -1.24, "rho": 0.33}. Below: conditional assigned branch.
- Stock +100 shares at 12.
- sell 1 SOFI261224C00014000 at 0.49 (mid 0.500, Δ 0.3750).

Option cash, natural / mid: 94.00 / 96.00. Including shares: -1,106.00 / -1,104.00. Spread drag 2.00. Max profit / loss: 294.00 / 1,106.00. Breakevens: 11.0600.

Net Greeks: {"delta": 62.5, "gamma": -18.05, "theta": 1.42, "vega": -1.4, "rho": -0.35}. Physical μ 0.025825, s 0.137734, mean spot 13.5553, E[P/L] 194.05.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,-6.00)(11.060000,0.00)(14.000000,294.00)(16.000000,294.00)}
```

### Collar

Source: chapters/skew.tex:80. SOFI 51 days. 

- Stock +100 shares at 13.085.
- buy 1 SOFI270115P00012000 at 0.67 (mid 0.665, Δ -0.3030).
- sell 1 SOFI270115C00014000 at 0.76 (mid 0.770, Δ 0.4266).

Option cash, natural / mid: 9.00 / 10.50. Including shares: -1,299.50 / -1,298.00. Spread drag 1.50. Max profit / loss: 100.50 / 99.50. Breakevens: 12.9950.

Net Greeks: {"delta": 27.04, "gamma": -2.64, "theta": 0.13, "vega": -0.21, "rho": -1.32}. Physical μ 0.044146, s 0.198656, mean spot 13.9481, E[P/L] 20.52.
Adjacent strike widths: 2. Absolute net premium / lowest width: 4.50%.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,-99.50)(12.000000,-99.50)(12.995000,0.00)(14.000000,100.50)(16.000000,100.50)}
```

### Call ratio backspread

Source: chapters/skew.tex:144. SPY 36 days. 

- sell 1 SPY261231C00716000 at 20.39 (mid 20.440, Δ 0.5333).
- buy 2 SPY261231C00751000 at 4.53 (mid 4.490, Δ 0.2117).

Option cash, natural / mid: 1,133.00 / 1,146.00. Including shares: 1,133.00 / 1,146.00. Spread drag 13.00. Max profit / loss: unbounded / 2,367.00. Breakevens: 727.3300, 774.6700.

Net Greeks: {"delta": -10.99, "gamma": 0.68, "theta": -3.46, "vega": 40.78, "rho": -6.64}. Physical μ 0.042623, s 0.088799, mean spot 749.7998, E[P/L] 1,701.10.
Adjacent strike widths: 35. Absolute net premium / lowest width: 32.37%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,1133.00)(716.000000,1133.00)(727.330000,-0.00)(751.000000,-2367.00)(774.670000,-0.00)(824.000000,4933.00)}
```

### Bullish risk reversal

Source: chapters/skew.tex:205. SPY 36 days. 

- sell 1 SPY261231P00673000 at 8.80 (mid 8.835, Δ -0.2237).
- buy 1 SPY261231C00750000 at 4.80 (mid 4.770, Δ 0.2207).

Option cash, natural / mid: 400.00 / 406.50. Including shares: 400.00 / 406.50. Spread drag 6.50. Max profit / loss: unbounded / 66,900.00. Breakevens: 669.0000.

Net Greeks: {"delta": 44.44, "gamma": 0.31, "theta": 7.68, "vega": -0.53, "rho": 31.76}. Physical μ 0.039072, s 0.063935, mean spot 745.7239, E[P/L] 1,997.00.
Adjacent strike widths: 77. Absolute net premium / lowest width: 5.19%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-6100.00)(669.000000,0.00)(673.000000,400.00)(750.000000,400.00)(824.000000,7800.00)}
```

### Event long straddle

Source: chapters/events.tex:133. SPY 36 days. 36-day expiry proxy. SPY is an ETF; no single-name earnings announcement or verified event premium. This is an expiry scenario, not a verified event entry.

- buy 1 SPY261231C00716000 at 20.49 (mid 20.440, Δ 0.5333).
- buy 1 SPY261231P00716000 at 20.16 (mid 20.080, Δ -0.4672).

Option cash, natural / mid: -4,065.00 / -4,052.00. Including shares: -4,065.00 / -4,052.00. Spread drag 13.00. Max profit / loss: unbounded / 4,065.00. Breakevens: 675.3500, 756.6500.

Net Greeks: {"delta": 6.61, "gamma": 1.56, "theta": -56.2, "vega": 178.69, "rho": 0.67}. Physical μ 0.000000, s 0.106559, mean spot 719.7598, E[P/L] 2,043.00.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,6735.00)(675.350000,-0.00)(716.000000,-4065.00)(756.650000,-0.00)(824.000000,6735.00)}
```

### Event short straddle

Source: chapters/events.tex:191. SPY 36 days. 36-day expiry proxy. SPY is an ETF; no single-name earnings announcement or verified event premium. This is an expiry scenario, not a verified event entry.

- sell 1 SPY261231C00716000 at 20.39 (mid 20.440, Δ 0.5333).
- sell 1 SPY261231P00716000 at 20.00 (mid 20.080, Δ -0.4672).

Option cash, natural / mid: 4,039.00 / 4,052.00. Including shares: 4,039.00 / 4,052.00. Spread drag 13.00. Max profit / loss: 4,039.00 / unbounded. Breakevens: 675.6100, 756.3900.

Net Greeks: {"delta": -6.61, "gamma": -1.56, "theta": 56.2, "vega": -178.69, "rho": -0.67}. Physical μ 0.000000, s 0.049727, mean spot 716.5704, E[P/L] 1,196.95.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-6761.00)(675.610000,0.00)(716.000000,4039.00)(756.390000,0.00)(824.000000,-6761.00)}
```

### Event short strangle

Source: chapters/events.tex:244. SPY 36 days. 36-day expiry proxy. SPY is an ETF; no single-name earnings announcement or verified event premium. This is an expiry scenario, not a verified event entry.

- sell 1 SPY261231P00667000 at 7.86 (mid 7.900, Δ -0.2010).
- sell 1 SPY261231C00752000 at 4.20 (mid 4.235, Δ 0.2031).

Option cash, natural / mid: 1,206.00 / 1,213.50. Including shares: 1,206.00 / 1,213.50. Spread drag 7.50. Max profit / loss: 1,206.00 / unbounded. Breakevens: 654.9400, 764.0600.

Net Greeks: {"delta": -0.21, "gamma": -1.16, "theta": 41.05, "vega": -126.61, "rho": 1.05}. Physical μ 0.000000, s 0.049727, mean spot 716.5704, E[P/L] 769.53.
Adjacent strike widths: 85. Absolute net premium / lowest width: 14.19%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-4694.00)(654.940000,0.00)(667.000000,1206.00)(752.000000,1206.00)(764.060000,0.00)(824.000000,-5994.00)}
```

### Protective put

Source: chapters/convexity.tex:76. SOFI 51 days. 51 DTE; the protective put ask exceeds the preferred 4% spot insurance budget.

- Stock +100 shares at 13.085.
- buy 1 SOFI270115P00012000 at 0.67 (mid 0.665, Δ -0.3030).

Option cash, natural / mid: -67.00 / -66.50. Including shares: -1,375.50 / -1,375.00. Spread drag 0.50. Max profit / loss: unbounded / 175.50. Breakevens: 13.7550.

Net Greeks: {"delta": 69.7, "gamma": 11.52, "theta": -0.99, "vega": 1.71, "rho": -0.65}. Physical μ 0.055182, s 0.231765, mean spot 14.2038, E[P/L] 85.97.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,-175.50)(12.000000,-175.50)(13.755000,-0.00)(16.000000,224.50)}
```

### Short stock plus long put

Source: chapters/convexity.tex:123. SOFI 51 days. 51 DTE; a short stock locate and borrow fee are unobserved.

- Stock -100 shares at 13.085.
- buy 1 SOFI270115P00012000 at 0.67 (mid 0.665, Δ -0.3030).

Option cash, natural / mid: -67.00 / -66.50. Including shares: 1,241.50 / 1,242.00. Spread drag 0.50. Max profit / loss: 2,441.50 / unbounded. Breakevens: 12.4150.

Net Greeks: {"delta": -130.3, "gamma": 11.52, "theta": -0.99, "vega": 1.71, "rho": -0.65}. Physical μ -0.121401, s 0.242801, mean spot 11.9358, E[P/L] 166.80.

```tex
\paychart[xmin=11,xmax=16,xtick={11,12,13,14,15,16}]{SOFI horizon spot (USD)}{%
  (11.000000,241.50)(12.000000,41.50)(12.415000,-0.00)(16.000000,-358.50)}
```

### OTM put spread hedge

Source: chapters/convexity.tex:181. SPY 36 days. Deltas meet the target bands; the best near-target hedge is cheaper than the usual 20–30% width budget.

- buy 1 SPY261231P00690000 at 12.21 (mid 12.170, Δ -0.3019).
- sell 1 SPY261231P00645000 at 5.29 (mid 5.320, Δ -0.1362).

Option cash, natural / mid: -692.00 / -685.00. Including shares: -692.00 / -685.00. Spread drag 7.00. Max profit / loss: 3,808.00 / 692.00. Breakevens: 683.0800.

Net Greeks: {"delta": -16.57, "gamma": 0.28, "theta": -5.58, "vega": 29.29, "rho": -12.38}. Physical μ -0.046175, s 0.081695, mean spot 685.6736, E[P/L] 1,058.02.
Adjacent strike widths: 45. Absolute net premium / lowest width: 15.38%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,3808.00)(645.000000,3808.00)(683.080000,-0.00)(690.000000,-692.00)(824.000000,-692.00)}
```

### Call calendar

Source: chapters/relative.tex:112. SPY 36 days. Mandated front/back tenors are 36/65 versus preferred 7–30/30–60 days.

- sell 1 SPY261231C00716000 at 20.39 (mid 20.440, Δ 0.5333).
- buy 1 SPY270129C00716000 at 27.76 (mid 27.670, Δ 0.5476).

Option cash, natural / mid: -737.00 / -723.00. Including shares: -737.00 / -723.00. Spread drag 14.00. Max profit / loss: 906.20 / 737.00. Breakevens: 693.5619, 740.0253.

Net Greeks: {"delta": 1.43, "gamma": -0.2, "theta": 7.21, "vega": 30.26, "rho": 29.23}. Physical μ 0.000000, s 0.046175, mean spot 716.4484, E[P/L] 51.13.
Residual IV 20.4115%, high-spot asymptote -737.00.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-734.49)(611.375000,-733.53)(614.750000,-732.24)(618.125000,-730.54)(621.500000,-728.31)(624.875000,-725.41)(628.250000,-721.69)(631.625000,-716.95)(635.000000,-710.98)(638.375000,-703.50)(641.750000,-694.22)(645.125000,-682.82)(648.500000,-668.92)(651.875000,-652.10)(655.250000,-631.92)(658.625000,-607.90)(662.000000,-579.52)(665.375000,-546.24)(668.750000,-507.50)(672.125000,-462.71)(675.500000,-411.29)(678.875000,-352.67)(682.250000,-286.26)(685.625000,-211.52)(689.000000,-127.92)(692.375000,-34.99)(693.561897,0.00)(695.750000,67.73)(699.125000,180.60)(702.500000,303.96)(705.875000,438.05)(709.250000,583.06)(712.625000,739.10)(716.000000,906.20)(719.375000,746.82)(722.750000,598.35)(726.125000,460.60)(729.500000,333.32)(732.875000,216.21)(736.250000,108.91)(739.625000,11.01)(740.025319,-0.00)(743.000000,-77.94)(746.375000,-158.41)(749.750000,-230.90)(753.125000,-295.92)(756.500000,-353.99)(759.875000,-405.63)(763.250000,-451.37)(766.625000,-491.69)(770.000000,-527.10)(773.375000,-558.05)(776.750000,-585.00)(780.125000,-608.36)(783.500000,-628.53)(786.875000,-645.87)(790.250000,-660.72)(793.625000,-673.38)(797.000000,-684.13)(800.375000,-693.22)(803.750000,-700.87)(807.125000,-707.30)(810.500000,-712.67)(813.875000,-717.13)(817.250000,-720.84)(820.625000,-723.90)(824.000000,-726.41)}
```

### Call diagonal

Source: chapters/relative.tex:176. SPY 36 days. 36-day front versus preferred 20–35; 65-day back. Check debit against width.

- sell 1 SPY261231C00739000 at 8.50 (mid 8.540, Δ 0.3240).
- buy 1 SPY270129C00716000 at 27.76 (mid 27.670, Δ 0.5476).

Option cash, natural / mid: -1,926.00 / -1,913.00. Including shares: -1,926.00 / -1,913.00. Spread drag 13.00. Max profit / loss: 1,139.45 / 1,926.00. Breakevens: 721.2678.

Net Greeks: {"delta": 22.36, "gamma": -0.24, "theta": -0.18, "vega": 38.82, "rho": 42.83}. Physical μ 0.024864, s 0.056831, mean spot 734.8884, E[P/L] 5.36.
Residual IV 20.4115%, high-spot asymptote 374.00.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-1923.49)(611.375000,-1922.53)(614.750000,-1921.24)(618.125000,-1919.54)(621.500000,-1917.31)(624.875000,-1914.41)(628.250000,-1910.69)(631.625000,-1905.95)(635.000000,-1899.98)(638.375000,-1892.50)(641.750000,-1883.22)(645.125000,-1871.82)(648.500000,-1857.92)(651.875000,-1841.10)(655.250000,-1820.92)(658.625000,-1796.90)(662.000000,-1768.52)(665.375000,-1735.24)(668.750000,-1696.50)(672.125000,-1651.71)(675.500000,-1600.29)(678.875000,-1541.67)(682.250000,-1475.26)(685.625000,-1400.52)(689.000000,-1316.92)(692.375000,-1223.99)(695.750000,-1121.27)(699.125000,-1008.40)(702.500000,-885.04)(705.875000,-750.95)(709.250000,-605.94)(712.625000,-449.90)(716.000000,-282.80)(719.375000,-104.68)(721.267803,-0.00)(722.750000,84.35)(726.125000,284.10)(729.500000,494.32)(732.875000,714.71)(736.250000,944.91)(739.000000,1139.45)(739.625000,1122.01)(743.000000,1033.06)(746.375000,952.59)(749.750000,880.10)(753.125000,815.08)(756.500000,757.01)(759.875000,705.37)(763.250000,659.63)(766.625000,619.31)(770.000000,583.90)(773.375000,552.95)(776.750000,526.00)(780.125000,502.64)(783.500000,482.47)(786.875000,465.13)(790.250000,450.28)(793.625000,437.62)(797.000000,426.87)(800.375000,417.78)(803.750000,410.13)(807.125000,403.70)(810.500000,398.33)(813.875000,393.87)(817.250000,390.16)(820.625000,387.10)(824.000000,384.59)}
```

### GP-selected bull call spread

Source: chapters/regime.tex:161. SPY 36 days. Scenario quantiles, not a fitted GP forecast; short nearest the 90th percentile.

- buy 1 SPY261231C00716000 at 20.49 (mid 20.440, Δ 0.5333).
- sell 1 SPY261231C00787000 at 0.36 (mid 0.370, Δ 0.0288).

Option cash, natural / mid: -2,013.00 / -2,007.00. Including shares: -2,013.00 / -2,007.00. Spread drag 6.00. Max profit / loss: 5,087.00 / 2,013.00. Breakevens: 736.1300.

Net Greeks: {"delta": 50.45, "gamma": 0.63, "theta": -27.34, "vega": 74.57, "rho": 33.63}. Physical μ 0.039072, s 0.053279, mean spot 745.2584, E[P/L] 1,096.38.
Adjacent strike widths: 71. Absolute net premium / lowest width: 28.35%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-2013.00)(716.000000,-2013.00)(736.130000,-0.00)(787.000000,5087.00)(824.000000,5087.00)}
```

### Edge-filtered long call

Source: chapters/microstructure.tex:97. SPY 36 days. OI and volume absent from snapshot.

- buy 1 SPY261231C00720000 at 18.08 (mid 18.030, Δ 0.4997).

Option cash, natural / mid: -1,808.00 / -1,803.00. Including shares: -1,808.00 / -1,803.00. Spread drag 5.00. Max profit / loss: unbounded / 1,808.00. Breakevens: 738.0800.

Net Greeks: {"delta": 49.97, "gamma": 0.85, "theta": -29.88, "vega": 89.65, "rho": 33.49}. Physical μ 0.042623, s 0.063935, mean spot 748.3774, E[P/L] 1,815.21.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-1808.00)(720.000000,-1808.00)(738.080000,0.00)(824.000000,8592.00)}
```

### Bull call spread

Source: chapters/mixed.tex:81. SPY 36 days. Maximum listed strike is just below 110% spot; debit/width misses 40–60%.

- buy 1 SPY261231C00708000 at 25.87 (mid 25.660, Δ 0.5955).
- sell 1 SPY261231C00787000 at 0.36 (mid 0.370, Δ 0.0288).

Option cash, natural / mid: -2,551.00 / -2,529.00. Including shares: -2,551.00 / -2,529.00. Spread drag 22.00. Max profit / loss: 5,349.00 / 2,551.00. Breakevens: 733.5100.

Net Greeks: {"delta": 56.67, "gamma": 0.58, "theta": -28.38, "vega": 72.3, "rho": 37.5}. Physical μ 0.039072, s 0.060383, mean spot 745.5593, E[P/L] 1,214.08.
Adjacent strike widths: 79. Absolute net premium / lowest width: 32.29%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-2551.00)(708.000000,-2551.00)(733.510000,-0.00)(787.000000,5349.00)(824.000000,5349.00)}
```

### Bull put spread

Source: chapters/mixed.tex:126. SPY 36 days. 

- sell 1 SPY261231P00715000 at 19.62 (mid 19.695, Δ -0.4598).
- buy 1 SPY261231P00679000 at 9.92 (mid 9.880, Δ -0.2488).

Option cash, natural / mid: 970.00 / 981.50. Including shares: 970.00 / 981.50. Spread drag 11.50. Max profit / loss: 970.00 / 2,630.00. Breakevens: 705.3000.

Net Greeks: {"delta": 21.1, "gamma": -0.24, "theta": -0.26, "vega": -17.96, "rho": 15.86}. Physical μ 0.028416, s 0.053279, mean spot 737.3592, E[P/L] 392.91.
Adjacent strike widths: 36. Absolute net premium / lowest width: 26.94%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-2630.00)(679.000000,-2630.00)(705.300000,-0.00)(715.000000,970.00)(824.000000,970.00)}
```

### Bear call spread

Source: chapters/mixed.tex:170. SPY 36 days. 

- sell 1 SPY261231C00720000 at 17.98 (mid 18.030, Δ 0.4997).
- buy 1 SPY261231C00772000 at 1.10 (mid 1.080, Δ 0.0716).

Option cash, natural / mid: 1,688.00 / 1,695.00. Including shares: 1,688.00 / 1,695.00. Spread drag 7.00. Max profit / loss: 1,688.00 / 3,512.00. Breakevens: 736.8800.

Net Greeks: {"delta": -42.81, "gamma": -0.46, "theta": 22.76, "vega": -58.94, "rho": -28.54}. Physical μ -0.024864, s 0.053279, mean spot 699.1014, E[P/L] 1,048.00.
Adjacent strike widths: 52. Absolute net premium / lowest width: 32.46%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,1688.00)(720.000000,1688.00)(736.880000,0.00)(772.000000,-3512.00)(824.000000,-3512.00)}
```

### Bear put spread

Source: chapters/mixed.tex:211. SPY 36 days. Minimum listed strike is just above 90% spot; debit/width misses 35–55%.

- buy 1 SPY261231P00715000 at 19.77 (mid 19.695, Δ -0.4598).
- sell 1 SPY261231P00645000 at 5.29 (mid 5.320, Δ -0.1362).

Option cash, natural / mid: -1,448.00 / -1,437.50. Including shares: -1,448.00 / -1,437.50. Spread drag 10.50. Max profit / loss: 5,552.00 / 1,448.00. Breakevens: 700.5200.

Net Greeks: {"delta": -32.36, "gamma": 0.44, "theta": -4.48, "vega": 40.12, "rho": -24.26}. Physical μ -0.046175, s 0.060383, mean spot 684.6363, E[P/L] 1,830.85.
Adjacent strike widths: 70. Absolute net premium / lowest width: 20.69%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,5552.00)(645.000000,5552.00)(700.520000,0.00)(715.000000,-1448.00)(824.000000,-1448.00)}
```

### Iron condor

Source: chapters/mixed.tex:275. SPY 36 days. Equal wings. The upper wing is under 5% from the short call. No archived equal width meets both 5–10% distances with both shorts at 15–25 delta.

- buy 1 SPY261231P00645000 at 5.35 (mid 5.320, Δ -0.1362).
- sell 1 SPY261231P00679000 at 9.84 (mid 9.880, Δ -0.2488).
- sell 1 SPY261231C00747000 at 5.62 (mid 5.660, Δ 0.2480).
- buy 1 SPY261231C00781000 at 0.58 (mid 0.560, Δ 0.0413).

Option cash, natural / mid: 953.00 / 966.00. Including shares: 953.00 / 966.00. Spread drag 13.00. Max profit / loss: 953.00 / 2,447.00. Breakevens: 669.4700, 756.5300.

Net Greeks: {"delta": -9.41, "gamma": -0.74, "theta": 19.47, "vega": -73.37, "rho": -5.68}. Physical μ 0.000000, s 0.046175, mean spot 716.4484, E[P/L] 475.35.
Adjacent strike widths: 34, 68, 34. Absolute net premium / lowest width: 28.03%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-2447.00)(645.000000,-2447.00)(669.470000,0.00)(679.000000,953.00)(747.000000,953.00)(756.530000,0.00)(781.000000,-2447.00)(824.000000,-2447.00)}
```

### Iron butterfly

Source: chapters/mixed.tex:323. SPY 36 days. 36 DTE versus preferred 7–30 DTE.

- buy 1 SPY261231P00663000 at 7.38 (mid 7.345, Δ -0.1873).
- sell 1 SPY261231P00716000 at 20.00 (mid 20.080, Δ -0.4672).
- sell 1 SPY261231C00716000 at 20.39 (mid 20.440, Δ 0.5333).
- buy 1 SPY261231C00769000 at 1.37 (mid 1.345, Δ 0.0855).

Option cash, natural / mid: 3,164.00 / 3,183.00. Including shares: 3,164.00 / 3,183.00. Spread drag 19.00. Max profit / loss: 3,164.00 / 2,136.00. Breakevens: 684.3600, 747.6400.

Net Greeks: {"delta": -16.79, "gamma": -0.72, "theta": 23.99, "vega": -83.13, "rho": -8.71}. Physical μ 0.000000, s 0.046175, mean spot 716.4484, E[P/L] 679.58.
Adjacent strike widths: 53, 53. Absolute net premium / lowest width: 59.70%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-2136.00)(663.000000,-2136.00)(684.360000,0.00)(716.000000,3164.00)(747.640000,0.00)(769.000000,-2136.00)(824.000000,-2136.00)}
```

### Put broken-wing butterfly

Source: chapters/mixed.tex:394. SPY 36 days. ATM body; $10 upper and $25 lower wing, require positive natural credit.

- buy 1 SPY261231P00726000 at 24.58 (mid 24.365, Δ -0.5448).
- sell 2 SPY261231P00716000 at 20.00 (mid 20.080, Δ -0.4672).
- buy 1 SPY261231P00691000 at 12.45 (mid 12.405, Δ -0.3072).

Option cash, natural / mid: 297.00 / 339.00. Including shares: 297.00 / 339.00. Spread drag 42.00. Max profit / loss: 1,297.00 / 1,203.00. Breakevens: 703.0300.

Net Greeks: {"delta": 8.24, "gamma": -0.12, "theta": 0.88, "vega": -10.65, "rho": 6.15}. Physical μ 0.007104, s 0.053279, mean spot 721.8110, E[P/L] -18.28.
Adjacent strike widths: 25, 10. Absolute net premium / lowest width: 11.88%.

```tex
\paychart[xmin=608,xmax=824,xtick={625,650,675,700,725,750,775,800}]{SPY horizon spot (USD)}{%
  (608.000000,-1203.00)(691.000000,-1203.00)(703.030000,-0.00)(716.000000,1297.00)(726.000000,297.00)(824.000000,297.00)}
```
