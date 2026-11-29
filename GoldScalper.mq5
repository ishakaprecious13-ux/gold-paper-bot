//+------------------------------------------------------------------+
//| GoldScalper.mq5 - small-basket gold scalper with hard risk limits |
//| DEMO ONLY until paper results justify more.                       |
//+------------------------------------------------------------------+
#property copyright "prototype"
#property version   "1.00"
#include <Trade\Trade.mqh>

input int    Signal            = 1;      // 1 = breakout (5 bars), 2 = EMA3/EMA8 cross
input int    MaxPositions      = 4;      // max open positions at once
input double RiskPerPosPct     = 0.5;    // % of balance risked per position (to its stop)
input double DailyLossLimitPct = 3.0;    // stop for the day if equity falls this % from day start
input double StopLossPrice     = 2.0;    // stop distance in PRICE units (gold: 2.0 = $2)
input double TakeProfitPrice   = 1.5;    // take-profit distance in PRICE units
input double MaxSpreadPrice    = 0.40;   // skip entries if spread is wider than this
input int    StartHourWAT      = 15;     // trading window start, Nigeria time (UTC+1)
input int    EndHourWAT        = 16;     // trading window end (exclusive)
input bool   CloseAtWindowEnd  = true;   // close all positions when the window ends
input long   MagicNumber       = 20261129;

CTrade   trade;
int      hEmaFast = INVALID_HANDLE, hEmaSlow = INVALID_HANDLE;
datetime lastBar = 0;
double   dayStartEquity = 0;
int      dayOfYear = -1;
bool     haltedToday = false;

int OnInit()
{
   if(AccountInfoInteger(ACCOUNT_MARGIN_MODE) == ACCOUNT_MARGIN_MODE_RETAIL_NETTING)
   {
      Print("Netting account detected: positions merge, so the position limit would not work. Use a hedging account.");
      return INIT_FAILED;
   }
   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(30);
   trade.SetTypeFillingBySymbol(_Symbol);
   if(_Period != PERIOD_M1) Print("Attach this EA to an M1 (1-minute) chart.");
   hEmaFast = iMA(_Symbol, PERIOD_M1, 3, 0, MODE_EMA, PRICE_CLOSE);
   hEmaSlow = iMA(_Symbol, PERIOD_M1, 8, 0, MODE_EMA, PRICE_CLOSE);
   if(hEmaFast == INVALID_HANDLE || hEmaSlow == INVALID_HANDLE) return INIT_FAILED;
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   if(hEmaFast != INVALID_HANDLE) IndicatorRelease(hEmaFast);
   if(hEmaSlow != INVALID_HANDLE) IndicatorRelease(hEmaSlow);
}

int HourWAT()
{
   MqlDateTime t;
   TimeToStruct(TimeGMT(), t);
   return (t.hour + 1) % 24;
}

bool InWindow()
{
   int h = HourWAT();
   if(StartHourWAT <= EndHourWAT) return (h >= StartHourWAT && h < EndHourWAT);
   return (h >= StartHourWAT || h < EndHourWAT);
}

int CountPositions(int &dir)
{
   dir = 0;
   int n = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong tk = PositionGetTicket(i);
      if(tk == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      n++;
      dir = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
   }
   return n;
}

void CloseAll()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong tk = PositionGetTicket(i);
      if(tk == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      trade.PositionClose(tk);
   }
}

void DailyCheck()
{
   MqlDateTime t;
   TimeToStruct(TimeCurrent(), t);
   if(t.day_of_year != dayOfYear)
   {
      dayOfYear = t.day_of_year;
      dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
      haltedToday = false;
   }
   if(!haltedToday && AccountInfoDouble(ACCOUNT_EQUITY) <= dayStartEquity * (1.0 - DailyLossLimitPct / 100.0))
   {
      haltedToday = true;
      CloseAll();
      Print("Daily loss limit hit. Trading halted until tomorrow.");
   }
}

double CalcLots()
{
   double risk      = AccountInfoDouble(ACCOUNT_BALANCE) * RiskPerPosPct / 100.0;
   double tickSize  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tickValue = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   if(tickSize <= 0 || tickValue <= 0) return 0;
   double lossPerLot = StopLossPrice / tickSize * tickValue;
   if(lossPerLot <= 0) return 0;
   double lots = risk / lossPerLot;
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double minL = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxL = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   if(step <= 0) step = 0.01;
   lots = MathFloor(lots / step) * step;
   if(lots < minL)
   {
      if(minL * lossPerLot > risk * 2.0)
      {
         Print("Minimum lot risks too much for this account size; skipping trade.");
         return 0;
      }
      lots = minL;
   }
   return NormalizeDouble(MathMin(lots, maxL), 2);
}

int GetSignal()
{
   if(Signal == 1)
   {
      MqlRates r[];
      ArraySetAsSeries(r, true);
      if(CopyRates(_Symbol, PERIOD_M1, 0, 10, r) < 8) return 0;
      double hh = r[2].high, ll = r[2].low;
      for(int i = 3; i <= 6; i++)
      {
         hh = MathMax(hh, r[i].high);
         ll = MathMin(ll, r[i].low);
      }
      double rg = r[1].high - r[1].low;
      if(rg <= 0) return 0;
      if(r[1].close > hh && (r[1].close - r[1].low) / rg > 0.75) return 1;
      if(r[1].close < ll && (r[1].high - r[1].close) / rg > 0.75) return -1;
      return 0;
   }
   double f[], s[];
   ArraySetAsSeries(f, true);
   ArraySetAsSeries(s, true);
   if(CopyBuffer(hEmaFast, 0, 0, 4, f) < 4 || CopyBuffer(hEmaSlow, 0, 0, 4, s) < 4) return 0;
   if(f[1] > s[1] && f[2] <= s[2]) return 1;
   if(f[1] < s[1] && f[2] >= s[2]) return -1;
   return 0;
}

void TryOpen(int sig)
{
   int dir;
   int n = CountPositions(dir);
   if(n >= MaxPositions) return;
   if(n > 0 && dir != sig) return;            // never hedge against open positions
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if(ask - bid > MaxSpreadPrice) return;
   double lots = CalcLots();
   if(lots <= 0) return;
   double minStop = (double)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   if(StopLossPrice < minStop || TakeProfitPrice < minStop)
   {
      Print("SL/TP closer than the broker minimum stop distance; skipping.");
      return;
   }
   int dg = _Digits;
   if(sig == 1)
      trade.Buy(lots, _Symbol, ask, NormalizeDouble(ask - StopLossPrice, dg), NormalizeDouble(ask + TakeProfitPrice, dg), "GS");
   else
      trade.Sell(lots, _Symbol, bid, NormalizeDouble(bid + StopLossPrice, dg), NormalizeDouble(bid - TakeProfitPrice, dg), "GS");
}

void OnTick()
{
   DailyCheck();
   if(haltedToday) return;
   if(!InWindow())
   {
      int d;
      if(CloseAtWindowEnd && CountPositions(d) > 0) CloseAll();
      return;
   }
   datetime bar = iTime(_Symbol, PERIOD_M1, 0);
   if(bar == lastBar) return;
   lastBar = bar;
   int sig = GetSignal();
   if(sig != 0) TryOpen(sig);
}
