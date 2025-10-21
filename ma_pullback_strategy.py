import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import warnings
import random
import time
import json
import os
from typing import Dict, List, Tuple, Optional, Any, Union
from enum import Enum
from sklearn.model_selection import ParameterGrid
from concurrent.futures import ProcessPoolExecutor, as_completed
from abc import ABC, abstractmethod

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='yfinance')
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Custom exceptions
class StrategyError(Exception):
    """Base exception for strategy-related errors."""
    pass

class BacktestError(StrategyError):
    """Raised when there's an error during backtesting."""
    pass

class LiveTradingError(StrategyError):
    """Raised when there's an error during live trading."""
    pass

class DataValidationError(StrategyError):
    """Raised when data validation fails."""
    pass

class ParameterError(StrategyError):
    """Raised when invalid parameters are provided."""
    pass

class OrderType(Enum):
    """Order types for trading."""
    MARKET = 'market'
    LIMIT = 'limit'
    STOP = 'stop'
    STOP_LIMIT = 'stop_limit'

class OrderSide(Enum):
    """Order sides (buy/sell)."""
    BUY = 'buy'
    SELL = 'sell'

class OrderStatus(Enum):
    """Order statuses."""
    NEW = 'new'
    FILLED = 'filled'
    CANCELED = 'canceled'
    REJECTED = 'rejected'

class MAPullbackStrategy:
    def __init__(self, symbol, start_date, end_date, ma_fast=15, ma_slow=45, risk_per_trade=20, tp1_dollar=0.5, tp2_dollar=1.0):
        """
        Initialize the 15/45 MA Pullback Strategy with Advanced Profit Management
        
        Parameters:
        - symbol: Stock/Asset symbol (e.g., 'AAPL')
        - start_date: Start date for backtesting (YYYY-MM-DD)
        - end_date: End date for backtesting (YYYY-MM-DD)
        - ma_fast: Period for fast moving average (default: 15)
        - ma_slow: Period for slow moving average (default: 45)
        - risk_per_trade: Fixed dollar amount to risk per trade (default: $20)
        - tp1_dollar: Take profit 1 in dollars (default: $50)
        - tp2_dollar: Take profit 2 in dollars (default: $100)
        """
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.ma_fast = ma_fast
        self.ma_slow = ma_slow
        self.risk_per_trade = risk_per_trade
        self.tp1_dollar = tp1_dollar
        self.tp2_dollar = tp2_dollar
        self.data = None
        self.trades = []
        self.signals = []
        
        # Risk Management Parameters
        self.max_position_size = 0.1  # 10% of portfolio per position
        self.max_portfolio_risk = 0.02  # 2% max portfolio risk per trade
        self.atr_period = 14  # ATR period for stop loss
        self.atr_multiplier = 2.0  # ATR multiplier for stop loss
        self.trailing_stop_atr = 1.5  # Trailing stop ATR multiplier
        self.max_trade_duration = 10  # Max holding period in days
        
        # Profit Management Parameters
        self.tp1_size = 0.5  # 50% of position for TP1
        self.tp2_size = 0.5  # 50% of position for TP2
        self.volatility_multiplier = 1.5  # Multiplier for volatility-based targets
        self.tp1_dollar = tp1_dollar  # First take profit in percentage (0.5%)
        self.tp2_dollar = tp2_dollar  # Second take profit in percentage (1.0%)
        self.min_holding_days = 3  # Minimum holding period before taking profits
        
    def fetch_data(self):
        """Fetch historical price data using yfinance"""
        print(f"Fetching data for {self.symbol} from {self.start_date} to {self.end_date}...")
        df = yf.download(self.symbol, start=self.start_date, end=self.end_date)
        df.rename(columns={'Close': 'close', 'Open': 'open', 'High': 'high', 'Low': 'low', 'Volume': 'volume'}, inplace=True)
        
        # Ensure we have enough data
        if len(df) < self.ma_slow + 1:
            raise ValueError(f"Not enough data points. Need at least {self.ma_slow + 1} bars, got {len(df)}")
            
        self.data = df
        return df
    
    def calculate_indicators(self):
        """Calculate technical indicators including risk management metrics"""
        if self.data is None:
            raise ValueError("Please fetch data first using fetch_data()")
            
        df = self.data.copy()
        
        # Calculate moving averages
        df['ma_fast'] = df['close'].rolling(window=self.ma_fast, min_periods=1).mean()
        df['ma_slow'] = df['close'].rolling(window=self.ma_slow, min_periods=1).mean()
        
        # Calculate trend direction (1 for uptrend, -1 for downtrend)
        df['trend'] = np.where(df['ma_fast'] > df['ma_slow'], 1, -1)
        
        # Calculate swing highs and lows (5-bar lookback)
        df['swing_high'] = df['high'].rolling(window=5, min_periods=1).max()
        df['swing_low'] = df['low'].rolling(window=5, min_periods=1).min()
        
        # Calculate ATR for stop loss and position sizing
        df['tr1'] = df['high'] - df['low']
        df['tr2'] = abs(df['high'] - df['close'].shift())
        df['tr3'] = abs(df['low'] - df['close'].shift())
        df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        df['atr'] = df['true_range'].rolling(window=self.atr_period).mean()
        
        # 1.1.1 Volume Moving Average (20-period)
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        
        # 2.1.1 Enhanced Position Sizing with Volume Confirmation
        # Calculate position size as a percentage of account
        atr_values = df['atr'].values
        volume_values = df['volume'].values
        volume_ma_values = df['volume_ma'].fillna(0).values  # Fill NA values with 0

        # Initialize position size array with default minimum position size
        position_sizes = np.ones(len(df)) * 0.01

        for i in range(len(df)):
            # Only process if we have valid ATR and volume data
            if pd.notna(atr_values[i]) and atr_values[i] > 0:
                # Calculate base position size for this bar
                base_size = self.risk_per_trade / (atr_values[i] * self.atr_multiplier)
                
                # Calculate volume factor with explicit type conversion
                if i < len(volume_values) and i < len(volume_ma_values):
                    vol_ratio = float(volume_values[i]) / float(volume_ma_values[i]) if volume_ma_values[i] > 0 else 1.0
                    vol_factor = min(1.5, max(0.5, vol_ratio))
                else:
                    vol_factor = 1.0
                
                # Calculate final position size with volume confirmation
                position_sizes[i] = min(1.0, max(0.01, base_size * vol_factor))

        # Assign the calculated position sizes to the dataframe
        df['position_size'] = position_sizes
        
        # 3.1.1-3.1.3 Two-stage Profit Taking
        # Calculate initial take profit levels
        df['tp1'] = df['close'] * (1 + (self.tp1_dollar / 100))  # First take profit
        df['tp2'] = df['close'] * (1 + (self.tp2_dollar / 100))  # Second take profit
        
        # Forward fill any NaN values
        df = df.ffill()
        
        self.data = df
        return df
    
    def calculate_position_size(self, entry_price, stop_loss, portfolio_value):
        """Calculate position size based on risk parameters"""
        # Calculate risk amount based on portfolio risk
        risk_amount = min(self.risk_per_trade, portfolio_value * self.max_portfolio_risk)
        
        # Calculate position size based on stop loss
        risk_per_share = abs(entry_price - stop_loss)
        if risk_per_share == 0:
            return 0
            
        position_size = risk_amount / risk_per_share
        
        # Apply position size limits
        max_position_value = portfolio_value * self.max_position_size
        max_position_size = max_position_value / entry_price
        
        return min(position_size, max_position_size)
    
    def calculate_dynamic_targets(self, atr, current_price, is_long):
        """
        Calculate dynamic profit targets based on volatility and two-stage profit taking
        
        Args:
            atr: Current ATR value
            current_price: Current price
            is_long: Boolean indicating if this is a long position
            
        Returns:
            tuple: (tp1, tp2) - Take profit levels
        """
        # Base targets from ATR
        atr_target = atr * self.volatility_multiplier
        
        # Two-stage profit taking
        if is_long:
            # TP1: First target (conservative)
            tp1 = current_price + (atr_target * 1.0)
            # TP2: Second target (more aggressive)
            tp2 = current_price + (atr_target * 2.0)
            
            # Apply dollar-based take profit if specified
            if hasattr(self, 'tp1_dollar') and hasattr(self, 'tp2_dollar'):
                tp1 = current_price * (1 + (self.tp1_dollar / 100))
                tp2 = current_price * (1 + (self.tp2_dollar / 100))
        else:
            # Similar logic for short positions
            tp1 = current_price - (atr_target * 1.0)
            tp2 = current_price - (atr_target * 2.0)
            
            if hasattr(self, 'tp1_dollar') and hasattr(self, 'tp2_dollar'):
                tp1 = current_price * (1 - (self.tp1_dollar / 100))
                tp2 = current_price * (1 - (self.tp2_dollar / 100))
        
        return tp1, tp2
        
    def generate_signals(self):
        """Generate trading signals with advanced profit management"""
        if self.data is None:
            raise ValueError("Please calculate indicators first using calculate_indicators()")
            
        df = self.data.copy()
        signals = []
        
        # Initialize portfolio tracking
        portfolio_value = 100000  # Starting portfolio value
        position = 0
        entry_price = 0
        stop_loss = 0
        trailing_stop = 0
        entry_date = None
        position_type = None  # 'LONG' or 'SHORT'
        tp1_hit = False
        remaining_position = 0
        
        for i in range(1, len(df)):
            current = df.iloc[i]
            previous = df.iloc[i-1]
            
            # Initialize signal with default values
            signal = {
                'date': current.name,
                'price': float(current['close']),
                'action': 'HOLD',
                'reason': '',
                'position_size': 0,
                'stop_loss': 0,
                'trailing_stop': 0,
                'portfolio_value': portfolio_value
            }
            
            try:
                # Get values safely
                current_trend = float(current['trend'])
                current_ma_fast = float(current['ma_fast'])
                previous_ma_fast = float(previous['ma_fast'])
                
                # Check for long entry with risk management
                atr = float(current['atr'])
                current_low = float(current['low'])
                current_close = float(current['close'])
                
                # Calculate stop loss and position size
                stop_loss_price = current_low - (atr * self.atr_multiplier)
                position_size = self.calculate_position_size(
                    entry_price=current_close,
                    stop_loss=stop_loss_price,
                    portfolio_value=portfolio_value
                )
                
                # Get necessary price values for long entry check
                previous_low = float(previous['low'])
                current_close = float(current['close'])
                previous_close = float(previous['close'])
                current_ma_slow = float(current['ma_slow'])
                previous_ma_slow = float(previous['ma_slow'])
                
                # Check if price has pulled back to 15-MA without closing beyond 45-MA
                price_touches_ma15 = (previous_low <= previous_ma_fast and 
                                    current_close > current_ma_fast and 
                                    previous_close <= previous_ma_fast)
                
                # Check if price is not on the other side of 45-MA
                price_not_beyond_ma45 = (current_close > current_ma_slow and 
                                       previous_close > previous_ma_slow)
                
                # Long entry condition
                if (current_trend == 1 and  # Uptrend
                    price_touches_ma15 and  # Price pulled back to 15-MA
                    price_not_beyond_ma45 and  # Price not beyond 45-MA
                    position == 0):  # Not already in a position
                    
                    stop_loss = float(current['swing_low'])
                    risk_per_share = current_close - stop_loss
                    
                    if risk_per_share > 0:  # Avoid division by zero
                        quantity = int(self.risk_per_trade / risk_per_share)
                        if quantity > 0:
                            # Calculate dynamic targets based on volatility
                            tp1, tp2 = self.calculate_dynamic_targets(
                                atr=atr,
                                current_price=current_close,
                                is_long=True
                            )
                            
                            # Calculate position sizes for TP1 and TP2
                            tp1_qty = int(quantity * self.tp1_size)
                            tp2_qty = quantity - tp1_qty  # Remaining for TP2
                            
                            signal.update({
                                'action': 'BUY',
                                'reason': 'Pullback to MA15 in uptrend',
                                'stop_loss': stop_loss,
                                'initial_stop': stop_loss,
                                'quantity': quantity,
                                'tp1': tp1,
                                'tp1_qty': tp1_qty,
                                'tp2': tp2,
                                'tp2_qty': tp2_qty,
                                'entry_date': current.name,
                                'position_type': 'LONG',
                                'tp1_hit': False
                            })
                
                # Get necessary price values for short entry check
                previous_high = float(previous['high'])
                
                # Check if price has pulled back to 15-MA without closing beyond 45-MA
                price_touches_ma15 = (previous_high >= previous_ma_fast and 
                                    current_close < current_ma_fast and 
                                    previous_close >= previous_ma_fast)
                
                # Check if price is not on the other side of 45-MA
                price_not_beyond_ma45 = (current_close < current_ma_slow and 
                                       previous_close < previous_ma_slow)
                
                # Short entry condition
                if (current_trend == -1 and  # Downtrend
                    price_touches_ma15 and  # Price pulled back to 15-MA
                    price_not_beyond_ma45 and  # Price not beyond 45-MA
                    position == 0):  # Not already in a position
                    
                    stop_loss = float(current['swing_high'])
                    risk_per_share = stop_loss - current_close
                    
                    if risk_per_share > 0:  # Avoid division by zero
                        quantity = int(self.risk_per_trade / risk_per_share)
                        if quantity > 0:
                            # Calculate dynamic targets based on volatility
                            tp1, tp2 = self.calculate_dynamic_targets(
                                atr=atr,
                                current_price=current_close,
                                is_long=False
                            )
                            
                            # Calculate position sizes for TP1 and TP2
                            tp1_qty = int(quantity * self.tp1_size)
                            tp2_qty = quantity - tp1_qty  # Remaining for TP2
                            
                            signal.update({
                                'action': 'SELL',
                                'reason': 'Pullback to MA15 in downtrend',
                                'stop_loss': stop_loss,
                                'initial_stop': stop_loss,
                                'quantity': quantity,
                                'tp1': tp1,
                                'tp1_qty': tp1_qty,
                                'tp2': tp2,
                                'tp2_qty': tp2_qty,
                                'entry_date': current.name,
                                'position_type': 'SHORT',
                                'tp1_hit': False
                            })
                
                # Check for trend change or price closing beyond 45-MA
                previous_trend = float(previous['trend'])
                
                # Check if price closed beyond 45-MA (which would invalidate the trend)
                if (current_trend == 1 and current_close < current_ma_slow) or \
                   (current_trend == -1 and current_close > current_ma_slow):
                    signal['reason'] = f"Price closed beyond 45-MA, waiting for new MA crossover"
                # Check for trend change
                elif current_trend != previous_trend:
                    signal['reason'] = f"Trend changed to {'UP' if current_trend > 0 else 'DOWN'}"
                
            except Exception as e:
                print(f"Error processing bar {i}: {str(e)}")
                signal['reason'] = f"Error: {str(e)[:50]}"
            
            # Check for exit conditions if in a position
            if position > 0 and entry_date is not None:
                current_price = current_close
                days_in_trade = (current.name - entry_date).days
                
                # Update trailing stop based on position type
                if position_type == 'LONG':
                    current_high = float(current['high'])
                    current_trailing_stop = current_high - (atr * self.trailing_stop_atr)
                    trailing_stop = max(trailing_stop, current_trailing_stop)
                    
                    # Check TP1 condition (only if minimum holding period has passed)
                    if not tp1_hit and days_in_trade >= self.min_holding_days and current_price >= signal.get('tp1', 0):
                        tp1_qty = signal.get('tp1_qty', 0)
                        if tp1_qty > 0:
                            # Take partial profit at TP1
                            signal.update({
                                'action': 'SELL',
                                'reason': 'TP1 Hit - Partial Profit',
                                'exit_price': signal['tp1'],
                                'exit_quantity': tp1_qty,
                                'partial_profit': True
                            })
                            portfolio_value += tp1_qty * signal['tp1']
                            remaining_position = position - tp1_qty
                            tp1_hit = True
                            
                            # Adjust stop to breakeven for remaining position
                            stop_loss = max(stop_loss, entry_price)
                            signal['stop_loss'] = stop_loss
                    
                    # Check TP2 condition (only after TP1 is hit)
                    elif tp1_hit and current_price >= signal.get('tp2', 0):
                        signal.update({
                            'action': 'SELL',
                            'reason': 'TP2 Hit - Full Exit',
                            'exit_price': signal['tp2'],
                            'exit_quantity': remaining_position,
                            'partial_profit': False
                        })
                        portfolio_value += remaining_position * signal['tp2']
                        position = 0
                    
                    # Check stop loss or trailing stop
                    elif float(current['low']) <= stop_loss:
                        signal.update({
                            'action': 'SELL',
                            'reason': 'Stop loss hit',
                            'exit_price': stop_loss,
                            'exit_quantity': remaining_position if tp1_hit else position,
                            'partial_profit': tp1_hit
                        })
                        portfolio_value += (remaining_position if tp1_hit else position) * stop_loss
                        position = 0
                    
                    # Check max trade duration
                    elif days_in_trade >= self.max_trade_duration:
                        signal.update({
                            'action': 'SELL',
                            'reason': 'Max trade duration reached',
                            'exit_price': current_price,
                            'exit_quantity': remaining_position if tp1_hit else position,
                            'partial_profit': tp1_hit
                        })
                        portfolio_value += (remaining_position if tp1_hit else position) * current_price
                        position = 0
                
                # Similar logic for SHORT positions (inverted)
                elif position_type == 'SHORT':
                    current_trailing_stop = float(current['low'].iloc[0]) + (atr * self.trailing_stop_atr)
                    trailing_stop = min(trailing_stop, current_trailing_stop) if trailing_stop != 0 else current_trailing_stop
                    
                    # TP1 logic for short
                    if not tp1_hit and days_in_trade >= self.min_holding_days and current_price <= signal.get('tp1', float('inf')):
                        tp1_qty = signal.get('tp1_qty', 0)
                        if tp1_qty > 0:
                            signal.update({
                                'action': 'BUY',
                                'reason': 'TP1 Hit - Partial Profit (Short)',
                                'exit_price': signal['tp1'],
                                'exit_quantity': tp1_qty,
                                'partial_profit': True
                            })
                            portfolio_value += (entry_price - signal['tp1']) * tp1_qty
                            remaining_position = position - tp1_qty
                            tp1_hit = True
                            stop_loss = min(stop_loss, entry_price)
                            signal['stop_loss'] = stop_loss
                    
                    # TP2 logic for short
                    elif tp1_hit and current_price <= signal.get('tp2', float('inf')):
                        signal.update({
                            'action': 'BUY',
                            'reason': 'TP2 Hit - Full Exit (Short)',
                            'exit_price': signal['tp2'],
                            'exit_quantity': remaining_position,
                            'partial_profit': False
                        })
                        portfolio_value += (entry_price - signal['tp2']) * remaining_position
                        position = 0
                    
                    # Stop loss for short
                    elif float(current['high']) >= stop_loss:
                        signal.update({
                            'action': 'BUY',
                            'reason': 'Stop loss hit (Short)',
                            'exit_price': stop_loss,
                            'exit_quantity': remaining_position if tp1_hit else position,
                            'partial_profit': tp1_hit
                        })
                        portfolio_value += (entry_price - stop_loss) * (remaining_position if tp1_hit else position)
                        position = 0
                    
                    # Max duration for short
                    elif days_in_trade >= self.max_trade_duration:
                        signal.update({
                            'action': 'BUY',
                            'reason': 'Max trade duration reached (Short)',
                            'exit_price': current_price,
                            'exit_quantity': remaining_position if tp1_hit else position,
                            'partial_profit': tp1_hit
                        })
                        portfolio_value += (entry_price - current_price) * (remaining_position if tp1_hit else position)
                        position = 0
                
                signal['trailing_stop'] = trailing_stop
                
                # Update portfolio value with current position value
                signal['portfolio_value'] = portfolio_value + (position * float(current['close']))
            
            signals.append(signal)
        
        self.signals = pd.DataFrame(signals).set_index('date')
        return self.signals
    
    def backtest(self):
        """Backtest the strategy and calculate performance metrics"""
        if self.signals is None or len(self.signals) == 0:
            raise ValueError("Please generate signals first using generate_signals()")
            
        trades = []
        position = None
        
        for i, (date, signal) in enumerate(self.signals.iterrows()):
            # Skip if no action or missing required fields
            if signal['action'] not in ['BUY', 'SELL'] or 'quantity' not in signal:
                continue
                
            if position is None:  # Open new position
                position = {
                    'entry_date': date,
                    'entry_price': float(signal['price']),
                    'action': signal['action'],
                    'quantity': int(signal['quantity']),
                    'stop_loss': float(signal.get('stop_loss', 0)),
                    'tp1': float(signal.get('tp1', 0)),
                    'tp2': float(signal.get('tp2', 0)),
                    'tp1_hit': False,
                    'exit_price': None,
                    'exit_date': None,
                    'pnl': 0,
                    'pnl_pct': 0,
                    'exit_reason': ''
                }
                trades.append(position)
            
            # Check for exit conditions if in position
            if position is not None and position['exit_date'] is None:
                try:
                    current_price = float(signal['price'])
                    
                    # Check stop loss
                    if ((position['action'] == 'BUY' and current_price <= position['stop_loss']) or
                        (position['action'] == 'SELL' and current_price >= position['stop_loss'])):
                        position['exit_date'] = date
                        position['exit_price'] = position['stop_loss']
                        position['exit_reason'] = 'STOP_LOSS'
                        
                    # Check take profit 1
                    elif not position['tp1_hit']:
                        if ((position['action'] == 'BUY' and current_price >= position['tp1']) or
                            (position['action'] == 'SELL' and current_price <= position['tp1'])):
                            position['tp1_hit'] = True
                            position['exit_reason'] = 'TP1_HIT'
                    
                    # Check take profit 2 (only if TP1 was hit)
                    elif position['tp1_hit']:
                        if ((position['action'] == 'BUY' and current_price >= position['tp2']) or
                            (position['action'] == 'SELL' and current_price <= position['tp2'])):
                            position['exit_date'] = date
                            position['exit_price'] = position['tp2']
                            position['exit_reason'] = 'TP2_HIT'
                    
                    # Calculate P&L for open positions
                    if position['exit_date'] is not None:
                        if position['action'] == 'BUY':
                            position['pnl'] = (position['exit_price'] - position['entry_price']) * position['quantity']
                        else:  # SELL
                            position['pnl'] = (position['entry_price'] - position['exit_price']) * position['quantity']
                        position['pnl_pct'] = (position['pnl'] / (position['entry_price'] * position['quantity'])) * 100
                        position = None  # Close position
                        
                except Exception as e:
                    print(f"Error processing exit conditions at {date}: {str(e)}")
                    continue
        
        self.trades = pd.DataFrame(trades)
        return self.trades
    
    def analyze_performance(self):
        """
        Analyze and print comprehensive performance metrics including:
        - Basic metrics (win rate, P&L)
        - Risk-adjusted returns (Sharpe, Sortino ratios)
        - Trade statistics (duration, MFE/MAE)
        - Drawdown analysis
        """
        if self.trades is None or len(self.trades) == 0:
            raise ValueError("No trades to analyze. Run backtest() first.")
            
        trades = self.trades.copy()
        
        # Calculate trade duration in days
        trades['duration'] = (trades['exit_date'] - trades['entry_date']).dt.days
        
        # Basic metrics
        total_trades = len(trades)
        winning_trades = len(trades[trades['pnl'] > 0])
        losing_trades = len(trades[trades['pnl'] < 0])
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # P&L metrics
        trades['pnl_pct'] = trades['pnl'] / (trades['entry_price'] * trades['quantity']) * 100
        total_pnl = trades['pnl'].sum()
        avg_win = trades[trades['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = abs(trades[trades['pnl'] < 0]['pnl'].mean()) if losing_trades > 0 else 0
        profit_factor = (winning_trades * avg_win) / (losing_trades * avg_loss) if losing_trades > 0 else float('inf')
        
        # Initialize daily returns series for risk metrics
        daily_returns = pd.Series(dtype=float)
        initial_capital = 10000  # Default starting capital
        
        # Ensure column names are in the correct case
        close_col = 'close' if 'close' in self.data.columns else 'Close'
        
        # Initialize daily P&L with proper index and ensure it's a float64 Series
        daily_pnl = pd.Series(0.0, index=self.data.index, dtype='float64')
        
        # Ensure the data index is timezone-naive if necessary
        if hasattr(daily_pnl.index, 'tz') and daily_pnl.index.tz is not None:
            daily_pnl.index = daily_pnl.index.tz_localize(None)
        
        # Ensure we have a clean copy of the price data with proper index
        price_data = self.data[close_col].astype(float).copy()
        if hasattr(price_data.index, 'tz') and price_data.index.tz is not None:
            price_data.index = price_data.index.tz_localize(None)
        
        for _, trade in trades.iterrows():
            try:
                # Ensure trade dates are timezone-naive for comparison
                entry_date = trade['entry_date'].tz_localize(None) if hasattr(trade['entry_date'], 'tz') and trade['entry_date'].tz is not None else trade['entry_date']
                exit_date = trade['exit_date'].tz_localize(None) if hasattr(trade['exit_date'], 'tz') and trade['exit_date'].tz is not None else trade['exit_date']
                
                # Get the trade mask
                mask = (daily_pnl.index >= entry_date) & (daily_pnl.index <= exit_date)
                
                if not mask.any():
                    continue  # Skip if no matching dates
                
                # Calculate P&L for this trade
                if trade['action'] == 'BUY':
                    trade_pnl = (price_data - float(trade['entry_price'])) * float(trade['quantity'])
                else:  # SELL
                    trade_pnl = (float(trade['entry_price']) - price_data) * float(trade['quantity'])
                
                # Add to daily P&L
                daily_pnl.loc[mask] += trade_pnl.loc[mask].fillna(0)
                
            except Exception as e:
                print(f"Warning: Error processing trade {_}: {str(e)}")
                continue
        
        # Calculate daily returns (percentage of initial capital)
        # Add a small constant to avoid division by zero
        daily_returns = daily_pnl.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        daily_returns = daily_returns[daily_returns != 0]  # Remove zero returns for cleaner analysis
        
        if len(daily_returns) == 0:
            print("Warning: No valid daily returns calculated. Using trade returns instead.")
            daily_returns = trades['pnl_pct'] / 100  # Fallback to trade returns
        
        # Risk metrics
        risk_free_rate = 0.05  # 5% annual risk-free rate
        trading_days_per_year = 252
        
        # Calculate daily risk metrics if we have enough data
        if len(daily_returns) > 1:
            # Annualized Sharpe Ratio
            excess_daily_returns = daily_returns - (risk_free_rate / trading_days_per_year)
            sharpe_ratio = np.sqrt(trading_days_per_year) * (excess_daily_returns.mean() / daily_returns.std())
            
            # Calculate Sortino Ratio (only downside deviation)
            target_return = risk_free_rate / trading_days_per_year
            downside_returns = daily_returns[daily_returns < target_return] - target_return
            
            if len(downside_returns) > 1:
                downside_dev = np.sqrt(np.mean(np.square(downside_returns)))
                sortino_ratio = np.sqrt(trading_days_per_year) * (daily_returns.mean() - target_return) / downside_dev
            else:
                sortino_ratio = float('inf')
        else:
            sharpe_ratio = 0
            sortino_ratio = 0
        
        # Maximum Favorable Excursion (MFE) and Maximum Adverse Excursion (MAE)
        trades['mfe'] = 0.0
        trades['mae'] = 0.0
        
        for idx, trade in trades.iterrows():
            mask = (self.data.index >= trade['entry_date']) & (self.data.index <= trade['exit_date'])
            trade_data = self.data.loc[mask].copy()
            
            # Get the correct column names (case-insensitive)
            high_col = 'high' if 'high' in trade_data.columns else 'High'
            low_col = 'low' if 'low' in trade_data.columns else 'Low'
            
            if trade['action'] == 'BUY':
                trade_data['high_pct'] = (trade_data[high_col] - trade['entry_price']) / trade['entry_price'] * 100
                trade_data['low_pct'] = (trade_data[low_col] - trade['entry_price']) / trade['entry_price'] * 100
                trades.at[idx, 'mfe'] = trade_data['high_pct'].max()
                trades.at[idx, 'mae'] = trade_data['low_pct'].min()
            else:  # SELL
                trade_data['high_pct'] = (trade['entry_price'] - trade_data[low_col]) / trade['entry_price'] * 100
                trade_data['low_pct'] = (trade['entry_price'] - trade_data[high_col]) / trade['entry_price'] * 100
                trades.at[idx, 'mfe'] = trade_data['high_pct'].max()
                trades.at[idx, 'mae'] = trade_data['low_pct'].min()
        
        # Calculate drawdown metrics
        equity_curve = initial_capital + daily_pnl.cumsum()
        running_max = equity_curve.cummax()
        drawdown = (equity_curve - running_max) / running_max * 100  # as percentage
        max_drawdown_pct = drawdown.min()
        max_drawdown = max_drawdown_pct * initial_capital / 100  # Calculate dollar amount of max drawdown
        
        # Calculate recovery factor
        if max_drawdown_pct < 0:
            recovery_factor = abs(total_pnl / (initial_capital * abs(max_drawdown_pct) / 100))
        else:
            recovery_factor = float('inf')
        
        # Calculate average trade duration
        avg_trade_duration = trades['duration'].mean()
        
        # Print performance summary
        print("\n=== Performance Summary ===")
        print(f"\n--- Basic Metrics ---")
        print(f"Total Trades: {total_trades}")
        print(f"Winning Trades: {winning_trades} ({win_rate:.2f}%)")
        print(f"Losing Trades: {losing_trades} ({(100 - win_rate):.2f}%)")
        print(f"Total P&L: ${total_pnl:,.2f}")
        print(f"Average Win: ${avg_win:,.2f}")
        print(f"Average Loss: ${avg_loss:,.2f}")
        print(f"Largest Win: ${trades['pnl'].max():,.2f}")
        print(f"Largest Loss: ${trades['pnl'].min():,.2f}")
        print(f"Profit Factor: {profit_factor:.2f}")
        
        print(f"\n--- Risk-Adjusted Returns ---")
        print(f"Sharpe Ratio (annualized): {sharpe_ratio:.2f}")
        print(f"Sortino Ratio (annualized): {sortino_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown_pct:.2f}% (${abs(max_drawdown_pct * initial_capital / 100):,.2f})")
        print(f"Recovery Factor: {recovery_factor:.2f}")
        
        print(f"\n--- Trade Statistics ---")
        print(f"Average Trade Duration: {avg_trade_duration:.1f} days")
        print(f"Average MFE: {trades['mfe'].mean():.2f}%")
        print(f"Average MAE: {trades['mae'].mean():.2f}%")
        print(f"MFE/MAE Ratio: {(trades['mfe'].mean() / abs(trades['mae'].mean())):.2f}" if trades['mae'].mean() != 0 else "MFE/MAE Ratio: N/A")
        
        # Plot performance metrics
        self._plot_performance_metrics(trades, equity_curve, drawdown)
        
        # Return metrics as dictionary
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'recovery_factor': recovery_factor,
            'avg_trade_duration': avg_trade_duration,
            'avg_mfe': trades['mfe'].mean(),
            'avg_mae': trades['mae'].mean(),
            'mfe_mae_ratio': (trades['mfe'].mean() / abs(trades['mae'].mean())) if trades['mae'].mean() != 0 else None
        }
        
    def _plot_performance_metrics(self, trades, equity_curve, drawdown):
        """Helper method to plot performance metrics"""
        plt.figure(figsize=(15, 15))
        
        # 1. Equity Curve with Drawdown
        plt.subplot(3, 1, 1)
        plt.plot(equity_curve.index, equity_curve, label='Equity Curve', linewidth=2)
        plt.fill_between(equity_curve.index, equity_curve, alpha=0.2)
        plt.title('Equity Curve')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 2. Drawdown
        plt.subplot(3, 1, 2)
        plt.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        plt.title('Drawdown')
        plt.grid(True, alpha=0.3)
        
        # 3. Trade Duration Histogram
        plt.subplot(3, 1, 3)
        plt.hist(trades['duration'], bins=20, alpha=0.7, color='blue')
        plt.axvline(trades['duration'].mean(), color='red', linestyle='dashed', linewidth=1, 
                   label=f'Avg: {trades["duration"].mean():.1f} days')
        plt.title('Trade Duration Distribution')
        plt.xlabel('Duration (days)')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 4. MFE/MAE Scatter Plot
        plt.figure(figsize=(12, 6))
        plt.scatter(trades['mfe'], trades['mae'], c=trades['pnl'], cmap='RdYlGn', alpha=0.7)
        plt.axhline(0, color='black', linestyle='-', alpha=0.5)
        plt.axvline(0, color='black', linestyle='-', alpha=0.5)
        plt.xlabel('Maximum Favorable Excursion (MFE) %')
        plt.ylabel('Maximum Adverse Excursion (MAE) %')
        plt.title('MFE vs MAE (Color: P&L)')
        plt.colorbar(label='P&L ($)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
    def plot_equity_curve(self):
        """
        Plot an enhanced equity curve with:
        - Running P&L
        - Drawdown
        - Trade entries and exits
        - Rolling Sharpe ratio
        """
        if self.trades is None or len(self.trades) == 0:
            raise ValueError("No trades to plot. Run backtest() first.")
            
        # Calculate running metrics
        trades = self.trades.copy()
        trades['cumulative_pnl'] = trades['pnl'].cumsum()
        trades['rolling_pnl'] = trades['pnl'].rolling(window=10, min_periods=1).mean()
        
        # Calculate drawdown
        running_max = trades['cumulative_pnl'].cummax()
        drawdown = trades['cumulative_pnl'] - running_max
        
        # Calculate rolling Sharpe ratio (21-day window)
        returns = trades['pnl'].pct_change()
        rolling_sharpe = returns.rolling(window=21, min_periods=1).mean() / returns.rolling(window=21, min_periods=1).std() * np.sqrt(252)
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(15, 12))
        gs = fig.add_gridspec(4, 1, height_ratios=[3, 1, 1, 1])
        
        # 1. Equity Curve
        ax1 = fig.add_subplot(gs[0])
        ax1.plot(trades.index, trades['cumulative_pnl'], 
                label=f'Equity (${trades["cumulative_pnl"].iloc[-1]:,.2f})', 
                linewidth=2, color='#1f77b4')
        
        # Mark entry and exit points
        for idx, trade in trades.iterrows():
            color = 'green' if trade['pnl'] > 0 else 'red'
            ax1.scatter(trade['entry_date'], 
                       trades.loc[idx, 'cumulative_pnl'] - trade['pnl'], 
                       color=color, edgecolor='black', zorder=5)
            ax1.scatter(trade['exit_date'], 
                       trades.loc[idx, 'cumulative_pnl'], 
                       color=color, marker='x', zorder=5)
        
        ax1.set_title(f'Enhanced Equity Curve - {self.symbol} ({self.start_date} to {self.end_date})')
        ax1.set_ylabel('Cumulative P&L ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Drawdown
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax2.fill_between(trades.index, drawdown, 0, color='red', alpha=0.3)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax2.set_ylabel('Drawdown ($)')
        ax2.grid(True, alpha=0.3)
        
        # 3. Rolling P&L
        ax3 = fig.add_subplot(gs[2], sharex=ax1)
        ax3.bar(trades.index, trades['pnl'], 
               color=['green' if x > 0 else 'red' for x in trades['pnl']],
               alpha=0.7)
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax3.set_ylabel('Daily P&L ($)')
        ax3.grid(True, alpha=0.3)
        
        # 4. Rolling Sharpe Ratio
        ax4 = fig.add_subplot(gs[3], sharex=ax1)
        ax4.plot(rolling_sharpe.index, rolling_sharpe, 
                color='purple', linewidth=1.5, alpha=0.8)
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax4.set_ylabel('21d Sharpe')
        ax4.set_xlabel('Date')
        ax4.grid(True, alpha=0.3)
        
        # Format x-axis
        plt.setp(ax1.get_xticklabels(), visible=False)
        plt.setp(ax2.get_xticklabels(), visible=False)
        plt.setp(ax3.get_xticklabels(), visible=False)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_strategy(self):
        """Plot the strategy with entry/exit signals"""
        if self.data is None or self.signals is None or len(self.trades) == 0:
            raise ValueError("Insufficient data to plot. Run fetch_data(), calculate_indicators(), and backtest() first.")
            
        plt.figure(figsize=(15, 10))
        
        # Plot price and moving averages
        plt.plot(self.data.index, self.data['close'], label='Price', alpha=0.5)
        plt.plot(self.data.index, self.data['ma_fast'], label=f'MA{self.ma_fast}', alpha=0.75)
        plt.plot(self.data.index, self.data['ma_slow'], label=f'MA{self.ma_slow}', alpha=0.75)
        
        # Plot buy signals
        buy_signals = self.signals[self.signals['action'] == 'BUY']
        plt.scatter(buy_signals.index, 
                   [self.data.loc[date, 'low'] * 0.995 for date in buy_signals.index],
                   color='green', marker='^', label='Buy Signal', alpha=1, s=100)
        
        # Plot sell signals
        sell_signals = self.signals[self.signals['action'] == 'SELL']
        plt.scatter(sell_signals.index, 
                   [self.data.loc[date, 'high'] * 1.005 for date in sell_signals.index],
                   color='red', marker='v', label='Sell Signal', alpha=1, s=100)
        
        # Plot trades
        for _, trade in self.trades.iterrows():
            if trade['action'] == 'BUY':
                plt.scatter(trade['entry_date'], trade['entry_price'], 
                           color='lime', marker='o', s=100, edgecolor='black')
                plt.scatter(trade['exit_date'], trade['exit_price'], 
                           color='black' if trade['pnl'] < 0 else 'gold', 
                           marker='o', s=100, edgecolor='black')
            else:  # SELL
                plt.scatter(trade['entry_date'], trade['entry_price'], 
                           color='red', marker='o', s=100, edgecolor='black')
                plt.scatter(trade['exit_date'], trade['exit_price'], 
                           color='black' if trade['pnl'] < 0 else 'gold',
                           marker='o', s=100, edgecolor='black')
        
        plt.title(f'{self.symbol} - 15/45 MA Pullback Strategy')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True)
        plt.show()

# Example usage
if __name__ == "__main__":
    try:
        print("=== 1-Minute 15/45 MA Pullback Strategy Backtest ===")
        print("Initializing strategy for 1-minute timeframe...")
        
        # Initialize strategy with 1-minute data parameters
        symbol = 'AAPL'  # You can change this to any liquid stock
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)  # Last 30 days
        
        # For 1-minute data, we need to adjust the parameters
        strategy = MAPullbackStrategy(
            symbol=symbol,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d'),
            ma_fast=15,      # 15-period (15 minutes) fast MA
            ma_slow=45,      # 45-period (45 minutes) slow MA
            risk_per_trade=10,  # Lower risk per trade for higher frequency
            tp1_dollar=0.2,     # $0.20 take profit at first target
            tp2_dollar=0.4      # $0.40 take profit at second target
        )
        
        # Override the fetch_data method to get 1-minute data in chunks
        def fetch_1min_data():
            print("\nFetching 1-minute market data...")
            
            # Calculate number of 7-day chunks needed
            total_days = (end_date - start_date).days + 1
            chunks = (total_days + 6) // 7  # Round up to ensure we get all data
            
            all_data = []
            
            for i in range(chunks):
                chunk_start = start_date + timedelta(days=i*7)
                chunk_end = min(chunk_start + timedelta(days=7), end_date)
                
                if chunk_start >= chunk_end:
                    continue
                    
                print(f"Fetching data for {chunk_start.date()} to {chunk_end.date()}...")
                
                try:
                    # Use yfinance's Ticker API for more reliable data fetching
                    ticker = yf.Ticker(symbol)
                    chunk = ticker.history(
                        start=chunk_start,
                        end=chunk_end,
                        interval='1m',
                        actions=False,
                        auto_adjust=True
                    )
                    
                    if not chunk.empty:
                        # Convert index to UTC if it's timezone-naive
                        if chunk.index.tz is None:
                            chunk.index = chunk.index.tz_localize('UTC')
                        
                        # Ensure we have the required columns
                        chunk = chunk.rename(columns={
                            'Open': 'open',
                            'High': 'high',
                            'Low': 'low',
                            'Close': 'close',
                            'Volume': 'volume'
                        })
                        
                        all_data.append(chunk)
                        print(f"  Fetched {len(chunk)} 1-minute bars")
                    else:
                        print(f"  No data for {chunk_start.date()} to {chunk_end.date()}")
                        
                except Exception as e:
                    print(f"  Error fetching data for {chunk_start.date()} to {chunk_end.date()}: {str(e)}")
                
                # Be nice to the API
                if i < chunks - 1:
                    time.sleep(1)
            
            if not all_data:
                raise ValueError("No data was fetched for the given date range")
                
            try:
                # Combine all chunks
                df = pd.concat(all_data).sort_index()
                
                # Remove any duplicate indices
                df = df[~df.index.duplicated(keep='first')]
                
                # Ensure we have all required columns
                required_columns = ['open', 'high', 'low', 'close', 'volume']
                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    raise ValueError(f"Missing required columns: {missing_columns}")
                    
                print("\nSuccessfully processed data with columns:", df.columns.tolist())
                print(f"Data range: {df.index[0]} to {df.index[-1]}")
                print(f"Total bars: {len(df)}")
                
                return df
                
            except Exception as e:
                print("\nError processing data:", str(e))
                print("DataFrame info:")
                if all_data:
                    print("Sample data:", all_data[0].head())
                raise
            
            # Ensure we have enough data
            if len(df) < strategy.ma_slow + 1:
                raise ValueError(f"Not enough data points. Need at least {strategy.ma_slow + 1} bars, got {len(df)}")
                
            print(f"\nSuccessfully fetched {len(df)} 1-minute bars from {df.index[0]} to {df.index[-1]}")
            
            # Set the data in the strategy instance
            strategy.data = df
            return df
        
        # Replace the fetch_data method for this instance
        strategy.fetch_data = fetch_1min_data
        
        # Run the strategy
        df = strategy.fetch_data()
        
        # Make sure data is properly set in the strategy instance
        if strategy.data is None and df is not None:
            strategy.data = df
            
        print("\nCalculating indicators for 1-minute data...")
        df = strategy.calculate_indicators()
        
        print("Generating trading signals...")
        signals = strategy.generate_signals()
        trade_signals = signals[signals['action'] != 'HOLD']
        print(f"Generated {len(trade_signals)} trading signals")
        
        # Adjust position sizing for higher frequency
        strategy.max_position_size = 0.05  # 5% of portfolio per position
        strategy.max_trade_duration = 240  # 4 hours in minutes
        
        print("\nRunning backtest on 1-minute data...")
        trades = strategy.backtest()
        
        if len(trades) > 0:
            # Analyze and plot results
            print("\nAnalyzing performance...")
            performance = strategy.analyze_performance()
            
            # Save results to CSV with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            signals_file = f'{symbol}_1min_signals_{timestamp}.csv'
            trades_file = f'{symbol}_1min_trades_{timestamp}.csv'
            
            signals.to_csv(signals_file)
            trades.to_csv(trades_file)
            print(f"\nSaved signals to {signals_file}")
            print(f"Saved trades to {trades_file}")
            
            # Show plots
            print("\nGenerating charts...")
            strategy.plot_strategy()
            strategy.plot_equity_curve()
            
        else:
            print("\nNo trades were generated during the backtest period.")
            print("Consider adjusting the strategy parameters or testing a different time period.")
            
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\nBacktest complete!")


class Backtester:
    """
    Advanced backtesting framework for the 15/45 MA Pullback Strategy.
    Supports walk-forward optimization, Monte Carlo simulation, and sensitivity analysis.
    """
    
    def __init__(self, strategy_class, symbol: str, initial_capital: float = 10000.0):
        """
        Initialize the backtester.
        
        Args:
            strategy_class: The strategy class to backtest
            symbol: Trading symbol (e.g., 'AAPL')
            initial_capital: Initial capital for backtesting (default: $10,000)
        """
        self.strategy_class = strategy_class
        self.symbol = symbol
        self.initial_capital = initial_capital
        self.results = {}
        
    def _validate_parameters(self, params: dict) -> None:
        """Validate strategy parameters."""
        required = ['ma_fast', 'ma_slow', 'risk_per_trade', 'tp1_dollar', 'tp2_dollar']
        for param in required:
            if param not in params:
                raise ParameterError(f"Missing required parameter: {param}")
                
    def _run_single_backtest(self, params: dict, train_data: pd.DataFrame, 
                           test_data: pd.DataFrame) -> dict:
        """Run a single backtest with given parameters and data."""
        try:
            # Initialize strategy with training data
            strategy = self.strategy_class(
                symbol=self.symbol,
                start_date=train_data.index[0].strftime('%Y-%m-%d'),
                end_date=train_data.index[-1].strftime('%Y-%m-%d'),
                **params
            )
            
            # Train on training data
            strategy.data = train_data.copy()
            strategy.calculate_indicators()
            
            # Test on test data
            test_strategy = self.strategy_class(
                symbol=self.symbol,
                start_date=test_data.index[0].strftime('%Y-%m-%d'),
                end_date=test_data.index[-1].strftime('%Y-%m-%d'),
                **params
            )
            test_strategy.data = test_data.copy()
            test_strategy.calculate_indicators()
            
            # Generate signals and run backtest
            test_strategy.generate_signals()
            trades = test_strategy.backtest()
            
            # Calculate performance metrics
            if len(trades) > 0:
                performance = test_strategy.analyze_performance(silent=True)
                return {
                    'params': params,
                    'performance': performance,
                    'trades': trades,
                    'equity_curve': performance['equity_curve'],
                    'status': 'success'
                }
            else:
                return {
                    'params': params,
                    'performance': {},
                    'trades': [],
                    'status': 'no_trades'
                }
                
        except Exception as e:
            return {
                'params': params,
                'error': str(e),
                'status': 'error'
            }
    
    def walk_forward_optimize(self, param_grid: dict, 
                            initial_train_size: float = 0.6, 
                            window_size: int = 252,  # ~1 year of trading days
                            min_train_size: int = 100,  # Minimum training set size
                            step_size: int = 63,  # ~3 months of trading days
                            n_jobs: int = -1) -> dict:
        """
        Perform walk-forward optimization.
        
        Args:
            param_grid: Dictionary of parameters to optimize
            initial_train_size: Initial training set size (0-1)
            window_size: Size of the rolling window (in trading days)
            min_train_size: Minimum number of days for training
            step_size: Number of days to move the window forward
            n_jobs: Number of parallel jobs (-1 for all cores)
            
        Returns:
            Dictionary containing optimization results
        """
        # Generate all parameter combinations
        param_combinations = list(ParameterGrid(param_grid))
        if not param_combinations:
            raise ParameterError("No parameter combinations to test")
            
        # Load data
        end_date = datetime.now()
        start_date = end_date - timedelta(days=window_size * 2)  # Extra buffer
        data = yf.download(self.symbol, start=start_date, end=end_date)
        
        if data.empty:
            raise DataValidationError(f"No data found for {self.symbol}")
            
        # Split data into training and test sets
        n_total = len(data)
        n_train = max(min_train_size, int(n_total * initial_train_size))
        
        results = []
        
        # Walk forward through the data
        for i in range(n_train, n_total - window_size, step_size):
            train_data = data.iloc[i-n_train:i]
            test_data = data.iloc[i:i+window_size]
            
            print(f"\nWalk-forward step: {i//step_size + 1}/{(n_total - window_size - n_train) // step_size + 1}")
            print(f"Training: {train_data.index[0].date()} to {train_data.index[-1].date()} ({len(train_data)} days)")
            print(f"Testing:  {test_data.index[0].date()} to {test_data.index[-1].date()} ({len(test_data)} days)")
            
            # Test all parameter combinations in parallel
            with ProcessPoolExecutor(max_workers=n_jobs if n_jobs > 0 else None) as executor:
                futures = []
                for params in param_combinations:
                    futures.append(executor.submit(
                        self._run_single_backtest, 
                        params, 
                        train_data.copy(), 
                        test_data.copy()
                    ))
                
                # Collect results
                for future in as_completed(futures):
                    result = future.result()
                    if result['status'] == 'success':
                        results.append(result)
                        print(f"Completed test with params: {result['params']}")
                    elif result['status'] == 'no_trades':
                        print(f"No trades with params: {result['params']}")
                    else:
                        print(f"Error with params {result['params']}: {result.get('error', 'Unknown error')}")
        
        # Find best parameters
        if not results:
            raise BacktestError("No successful backtests completed")
            
        best_result = max(results, key=lambda x: x['performance'].get('sharpe_ratio', -np.inf))
        
        # Save results
        self.results = {
            'all_results': results,
            'best_params': best_result['params'],
            'best_performance': best_result['performance'],
            'best_trades': best_result['trades']
        }
        
        return self.results
    
    def monte_carlo_simulation(self, n_simulations: int = 1000, 
                             confidence_level: float = 0.95) -> dict:
        """
        Perform Monte Carlo simulation on the strategy's returns.
        
        Args:
            n_simulations: Number of simulations to run
            confidence_level: Confidence level for VaR/CVaR (0-1)
            
        Returns:
            Dictionary containing simulation results
        """
        if not hasattr(self, 'results') or not self.results:
            raise BacktestError("Run walk_forward_optimize first")
            
        # Get returns from best performing strategy
        returns = self.results['best_performance']['returns'].dropna()
        if len(returns) < 10:
            raise BacktestError("Insufficient return data for simulation")
            
        # Calculate statistics
        mu, sigma = returns.mean(), returns.std()
        
        # Run simulations
        sim_returns = np.random.normal(mu, sigma, (n_simulations, len(returns)))
        
        # Calculate metrics
        final_values = (1 + sim_returns).cumprod(axis=1)[:, -1] * self.initial_capital
        
        # Calculate VaR and CVaR
        var = np.percentile(final_values, (1 - confidence_level) * 100)
        cvar = final_values[final_values <= var].mean()
        
        # Calculate probability of loss
        prob_loss = (final_values < self.initial_capital).mean()
        
        # Calculate expected shortfall
        expected_shortfall = self.initial_capital - cvar
        
        # Save results
        self.mc_results = {
            'mean_final_value': final_values.mean(),
            'median_final_value': np.median(final_values),
            'std_final_value': final_values.std(),
            'var': var,
            'cvar': cvar,
            'expected_shortfall': expected_shortfall,
            'prob_loss': prob_loss,
            'confidence_level': confidence_level,
            'n_simulations': n_simulations
        }
        
        return self.mc_results
    
    def sensitivity_analysis(self, base_params: dict, param_ranges: dict, 
                           n_samples: int = 10) -> dict:
        """
        Perform sensitivity analysis on strategy parameters.
        
        Args:
            base_params: Base parameters for the strategy
            param_ranges: Dictionary of parameter ranges to test
            n_samples: Number of samples per parameter
            
        Returns:
            Dictionary containing sensitivity analysis results
        """
        results = []
        
        # Test each parameter individually
        for param_name, param_range in param_ranges.items():
            print(f"\nTesting sensitivity to {param_name}...")
            
            # Generate parameter values to test
            if isinstance(param_range, (list, tuple)):
                param_values = np.linspace(param_range[0], param_range[1], n_samples)
            else:
                param_values = [param_range]  # Single value, use as is
                
            for value in param_values:
                # Create parameter set
                params = base_params.copy()
                params[param_name] = float(value) if isinstance(value, (int, float)) else value
                
                try:
                    # Run backtest
                    strategy = self.strategy_class(
                        symbol=self.symbol,
                        start_date=base_params.get('start_date', '2020-01-01'),
                        end_date=base_params.get('end_date', '2023-01-01'),
                        **{k: v for k, v in params.items() 
                          if k in ['ma_fast', 'ma_slow', 'risk_per_trade', 
                                 'tp1_dollar', 'tp2_dollar']}
                    )
                    
                    # Fetch data and run strategy
                    strategy.fetch_data()
                    strategy.calculate_indicators()
                    strategy.generate_signals()
                    trades = strategy.backtest()
                    
                    if len(trades) > 0:
                        performance = strategy.analyze_performance(silent=True)
                        results.append({
                            'parameter': param_name,
                            'value': value,
                            'sharpe_ratio': performance.get('sharpe_ratio', 0),
                            'total_return': performance.get('total_return', 0),
                            'max_drawdown': performance.get('max_drawdown', 0),
                            'win_rate': performance.get('win_rate', 0),
                            'n_trades': len(trades)
                        })
                        print(f"  {param_name}={value}: Sharpe={results[-1]['sharpe_ratio']:.2f}, "
                              f"Return={results[-1]['total_return']:.1%}")
                    else:
                        print(f"  {param_name}={value}: No trades")
                        
                except Exception as e:
                    print(f"  Error with {param_name}={value}: {str(e)}")
                          
        # Save results
        self.sensitivity_results = results
        return results
    
    def plot_optimization_results(self, save_path: str = None) -> None:
        """Plot optimization results."""
        if not hasattr(self, 'results') or not self.results:
            raise BacktestError("No optimization results to plot")
            
        results = self.results.get('all_results', [])
        if not results:
            raise BacktestError("No results to plot")
            
        # Prepare data for plotting
        x = [i for i in range(len(results))]
        sharpe = [r['performance'].get('sharpe_ratio', 0) for r in results]
        returns = [r['performance'].get('total_return', 0) for r in results]
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot Sharpe ratios
        ax1.bar(x, sharpe, color='skyblue')
        ax1.set_title('Sharpe Ratio by Parameter Set')
        ax1.set_ylabel('Sharpe Ratio')
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        
        # Plot total returns
        ax2.bar(x, returns, color='lightgreen')
        ax2.set_title('Total Return by Parameter Set')
        ax2.set_ylabel('Total Return (%)')
        ax2.set_xlabel('Parameter Set')
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class LiveTrader:
    """
    Live trading implementation for the 15/45 MA Pullback Strategy.
    Handles broker API integration, order management, and real-time monitoring.
    """
    
    def __init__(self, strategy: MAPullbackStrategy, broker_api=None, paper_trading: bool = True):
        """
        Initialize the live trader.
        
        Args:
            strategy: Initialized MAPullbackStrategy instance
            broker_api: Optional broker API client
            paper_trading: If True, use paper trading mode (default: True)
        """
        self.strategy = strategy
        self.broker_api = broker_api
        self.paper_trading = paper_trading
        self.active_orders = {}
        self.positions = {}
        self.account_info = {}
        self.last_update = None
        
        # Initialize logging
        self.setup_logging()
        
    def setup_logging(self) -> None:
        """Set up logging for live trading."""
        import logging
        from logging.handlers import RotatingFileHandler
        
        log_dir = 'logs'
        os.makedirs(log_dir, exist_ok=True)
        
        self.logger = logging.getLogger('live_trader')
        self.logger.setLevel(logging.INFO)
        
        # Create file handler
        log_file = os.path.join(log_dir, f"{self.strategy.symbol.lower()}_trading.log")
        file_handler = RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5)
        file_handler.setLevel(logging.INFO)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers to logger
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
    def connect_to_broker(self) -> bool:
        """Connect to the broker's API."""
        try:
            if self.broker_api is None:
                # Initialize default broker API if not provided
                self.logger.info("No broker API provided, using paper trading mode")
                return True
                
            # Attempt to connect to broker
            self.broker_api.connect()
            self.logger.info("Successfully connected to broker API")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect to broker: {str(e)}")
            raise LiveTradingError(f"Broker connection failed: {str(e)}")
    
    def get_account_info(self) -> dict:
        """Get current account information."""
        try:
            if self.paper_trading:
                # Simulate account info for paper trading
                self.account_info = {
                    'equity': 10000.0,  # Default paper trading balance
                    'cash': 10000.0,
                    'buying_power': 20000.0,  # 2x leverage
                    'day_trades_remaining': 3,
                    'last_updated': datetime.now()
                }
            else:
                # Get real account info from broker
                self.account_info = self.broker_api.get_account()
                
            self.last_update = datetime.now()
            return self.account_info
            
        except Exception as e:
            self.logger.error(f"Failed to get account info: {str(e)}")
            raise LiveTradingError(f"Failed to get account info: {str(e)}")
    
    def get_market_data(self, symbol: str = None, interval: str = '1d', 
                       lookback: str = '30d') -> pd.DataFrame:
        """
        Get market data for the specified symbol and interval.
        
        Args:
            symbol: Trading symbol (default: strategy symbol)
            interval: Data interval (1m, 5m, 15m, 1h, 1d, etc.)
            lookback: Lookback period (e.g., '1d', '5d', '1mo', '1y')
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            symbol = symbol or self.strategy.symbol
            self.logger.debug(f"Fetching {interval} data for {symbol} (last {lookback})")
            
            if self.paper_trading:
                # Use yfinance for paper trading
                data = yf.download(
                    symbol, 
                    period=lookback,
                    interval=interval,
                    prepost=False,
                    progress=False
                )
            else:
                # Use broker API for live trading
                data = self.broker_api.get_bars(
                    symbol=symbol,
                    timeframe=interval,
                    limit=1000,  # Adjust based on broker limits
                    end=datetime.now()
                )
                
            if data.empty:
                raise DataValidationError(f"No data returned for {symbol}")
                
            return data
            
        except Exception as e:
            self.logger.error(f"Failed to get market data: {str(e)}")
            raise LiveTradingError(f"Failed to get market data: {str(e)}")
    
    def submit_order(self, symbol: str, side: str, order_type: str, 
                    qty: float, price: float = None, 
                    stop_price: float = None, **kwargs) -> dict:
        """
        Submit an order to the broker.
        
        Args:
            symbol: Trading symbol
            side: 'buy' or 'sell'
            order_type: 'market', 'limit', 'stop', 'stop_limit'
            qty: Quantity to trade
            price: Limit price (for limit/stop_limit orders)
            stop_price: Stop price (for stop/stop_limit orders)
            **kwargs: Additional order parameters
            
        Returns:
            Order confirmation
        """
        try:
            order_id = f"{int(time.time())}-{random.randint(1000, 9999)}"
            
            if self.paper_trading:
                # Simulate order execution
                self.logger.info(
                    f"[PAPER] {side.upper()} {qty} {symbol} {order_type} "
                    f"@ {price if price else 'MARKET'}"
                    f"{' stop=' + str(stop_price) if stop_price else ''}"
                )
                
                # Simulate execution
                time.sleep(0.5)  # Simulate network delay
                
                # Get current price for market orders
                if order_type == 'market' and price is None:
                    data = self.get_market_data(symbol, interval='1m', lookback='1d')
                    price = data['close'].iloc[-1]
                    
                # Create order confirmation
                order = {
                    'id': order_id,
                    'symbol': symbol,
                    'side': side,
                    'type': order_type,
                    'qty': qty,
                    'price': price,
                    'stop_price': stop_price,
                    'status': 'filled',
                    'filled_qty': qty,
                    'filled_avg_price': price,
                    'created_at': datetime.now(),
                    'updated_at': datetime.now()
                }
                
                # Update positions
                if side == 'buy':
                    self.positions[symbol] = self.positions.get(symbol, 0) + qty
                else:
                    self.positions[symbol] = self.positions.get(symbol, 0) - qty
                    
                self.logger.info(f"[PAPER] Order {order_id} filled: {qty} {symbol} @ {price}")
                return order
                
            else:
                # Submit real order to broker
                order = self.broker_api.submit_order(
                    symbol=symbol,
                    side=side,
                    type=order_type,
                    qty=qty,
                    price=price,
                    stop_price=stop_price,
                    **kwargs
                )
                
                self.active_orders[order['id']] = order
                self.logger.info(f"Submitted {order_type} order: {order}")
                return order
                
        except Exception as e:
            self.logger.error(f"Order submission failed: {str(e)}")
            raise LiveTradingError(f"Order submission failed: {str(e)}")
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an active order."""
        try:
            if self.paper_trading:
                if order_id in self.active_orders:
                    self.logger.info(f"[PAPER] Cancel order {order_id}")
                    del self.active_orders[order_id]
                    return True
                return False
            else:
                result = self.broker_api.cancel_order(order_id)
                if result:
                    self.logger.info(f"Cancelled order {order_id}")
                    self.active_orders.pop(order_id, None)
                return result
                
        except Exception as e:
            self.logger.error(f"Failed to cancel order {order_id}: {str(e)}")
            raise LiveTradingError(f"Failed to cancel order: {str(e)}")
    
    def get_positions(self) -> dict:
        """Get current positions."""
        try:
            if self.paper_trading:
                return self.positions
            else:
                return self.broker_api.get_positions()
                
        except Exception as e:
            self.logger.error(f"Failed to get positions: {str(e)}")
            raise LiveTradingError(f"Failed to get positions: {str(e)}")
    
    def run_strategy(self, interval: str = '1d', 
                    lookback: str = '30d') -> None:
        """
        Run the strategy in live trading mode.
        
        Args:
            interval: Data interval for strategy (default: '1d')
            lookback: Lookback period for historical data
        """
        self.logger.info("Starting live trading...")
        
        try:
            # Initial setup
            self.get_account_info()
            
            # Main trading loop
            while True:
                try:
                    # Update account info
                    self.get_account_info()
                    
                    # Get latest market data
                    data = self.get_market_data(
                        symbol=self.strategy.symbol,
                        interval=interval,
                        lookback=lookback
                    )
                    
                    if data.empty:
                        self.logger.warning("No data received, waiting...")
                        time.sleep(60)  # Wait 1 minute before retry
                        continue
                    
                    # Update strategy data and calculate indicators
                    self.strategy.data = data
                    self.strategy.calculate_indicators()
                    
                    # Generate signals
                    signals = self.strategy.generate_signals()
                    latest_signal = signals.iloc[-1]
                    
                    # Check for new signals
                    if latest_signal['signal'] == 'BUY':
                        # Calculate position size based on risk
                        price = latest_signal['close']
                        stop_loss = latest_signal.get('stop_loss', price * 0.98)  # 2% stop loss
                        position_size = self.strategy.calculate_position_size(
                            entry_price=price,
                            stop_loss=stop_loss,
                            portfolio_value=self.account_info.get('equity', 10000)
                        )
                        
                        if position_size > 0:
                            self.submit_order(
                                symbol=self.strategy.symbol,
                                side='buy',
                                order_type='market',
                                qty=position_size
                            )
                    
                    elif latest_signal['signal'] == 'SELL':
                        # Close existing long position
                        position = self.get_positions().get(self.strategy.symbol, 0)
                        if position > 0:
                            self.submit_order(
                                symbol=self.strategy.symbol,
                                side='sell',
                                order_type='market',
                                qty=position
                            )
                    
                    # Check for open orders and manage positions
                    self.manage_positions()
                    
                    # Log status
                    self.log_status()
                    
                    # Sleep until next interval
                    time.sleep(self._get_sleep_interval(interval))
                    
                except Exception as e:
                    self.logger.error(f"Error in trading loop: {str(e)}", exc_info=True)
                    time.sleep(60)  # Wait before retry
                    
        except KeyboardInterrupt:
            self.logger.info("Live trading stopped by user")
        except Exception as e:
            self.logger.error(f"Critical error in live trading: {str(e)}", exc_info=True)
            raise
    
    def manage_positions(self) -> None:
        """Manage open positions and update stop losses/take profits."""
        try:
            positions = self.get_positions()
            
            for symbol, position in positions.items():
                if position['qty'] == 0:
                    continue
                    
                # Get current market data
                data = self.get_market_data(symbol, interval='1m', lookback='1d')
                current_price = data['close'].iloc[-1]
                
                # Update stop loss (trailing stop logic)
                # Implementation depends on your strategy's position management rules
                
        except Exception as e:
            self.logger.error(f"Error managing positions: {str(e)}")
    
    def log_status(self) -> None:
        """Log current trading status."""
        try:
            positions = self.get_positions()
            status = {
                'timestamp': datetime.now().isoformat(),
                'equity': self.account_info.get('equity', 0),
                'cash': self.account_info.get('cash', 0),
                'positions': positions,
                'open_orders': len(self.active_orders)
            }
            
            self.logger.info(
                f"Status - Equity: ${status['equity']:,.2f}, "
                f"Cash: ${status['cash']:,.2f}, "
                f"Positions: {len(positions)}, "
                f"Open Orders: {status['open_orders']}"
            )
            
        except Exception as e:
            self.logger.error(f"Error logging status: {str(e)}")
    
    def _get_sleep_interval(self, interval: str) -> int:
        """Get sleep interval in seconds based on data interval."""
        if interval.endswith('m'):
            return int(interval[:-1]) * 60  # Convert minutes to seconds
        elif interval.endswith('h'):
            return int(interval[:-1]) * 3600  # Convert hours to seconds
        elif interval.endswith('d'):
            return 24 * 3600  # Check once per day
        else:
            return 300  # Default: 5 minutes
