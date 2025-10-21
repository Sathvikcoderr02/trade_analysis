# 15/45 MA Pullback Trading Strategy

## What is this?
This is a trading strategy that uses Moving Averages (MA) to find good times to buy and sell stocks. It's designed to help make trading decisions based on price movements.

## How It Works

### The Basic Idea
1. The strategy uses two moving averages:
   - Fast MA (15 periods)
   - Slow MA (45 periods)
2. When the fast MA crosses above the slow MA, it might be a good time to buy
3. When the fast MA crosses below the slow MA, it might be a good time to sell

### Key Features
- **Smart Position Sizing**: Decides how much to invest based on risk
- **Volume Confirmation**: Checks if other traders are interested too
- **Stop Loss**: Automatically sells if the price goes down too much
- **Take Profit**: Sells when the price reaches a good profit level

## What's in the Code

### Main File: `ma_pullback_strategy.py`
- Fetches stock price data
- Calculates technical indicators
- Generates buy/sell signals
- Simulates trades to test the strategy
- Shows performance results

### Key Functions
1. `fetch_data()` - Gets stock price history
2. `calculate_indicators()` - Calculates MAs and other technical stuff
3. `generate_signals()` - Finds good times to buy and sell
4. `backtest()` - Tests how well the strategy would have worked
5. `plot_strategy()` - Shows a chart of the trades

## How to Use It

1. **Setup**
   - Make sure you have Python installed
   - Install required packages: `pandas numpy yfinance matplotlib`

2. **Run the Strategy**
   ```python
   python ma_pullback_strategy.py
   ```

3. **Customize**
   - Change the stock symbol
   - Adjust the moving average periods
   - Set your own risk levels

## What We Fixed
- Fixed position sizing calculations
- Improved volume analysis
- Made the code more reliable
- Added error handling

## Next Steps
- Try different stocks
- Test with different time periods
- Add more technical indicators
- Connect to a real trading account

## Need Help?
If something's not working or you have questions, feel free to ask!
