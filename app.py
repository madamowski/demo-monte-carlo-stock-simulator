import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Monte Carlo Stock Simulator",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 Monte Carlo Stock Price Simulator")
st.markdown("Simulate future stock price paths based on historical volatility and returns")

# S&P 500 tickers - sample list of popular stocks
SP500_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK.B", "JPM", "V",
    "JNJ", "WMT", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "KO", "PEP",
    "COST", "AVGO", "TMO", "MCD", "CSCO", "ACN", "ABT", "DHR", "ADBE", "CRM"
]

# Sidebar controls
st.sidebar.header("Simulation Parameters")

# Ticker selection
ticker = st.sidebar.selectbox("Select Stock Ticker", SP500_TICKERS, index=0)

# Simulation parameters
n_simulations = st.sidebar.slider("Number of Simulations", 100, 5000, 1000, 100)
forecast_days = st.sidebar.slider("Forecast Days", 30, 365, 252, 30)
confidence_level = st.sidebar.slider("Confidence Interval (%)", 80, 99, 95, 1)

# Calculate confidence bounds
lower_bound = (100 - confidence_level) / 2
upper_bound = 100 - lower_bound

# Run simulation button
if st.sidebar.button("Run Simulation", type="primary"):
    
    try:
        with st.spinner(f"Downloading {ticker} data..."):
            # Step 1: Download data from Yahoo Finance
            df = yf.download(ticker, period="1y", progress=False)
            
            if df.empty:
                st.error(f"No data found for ticker {ticker}")
                st.stop()
            
            prices = df['Close']
            
        with st.spinner("Running Monte Carlo simulation..."):
            # Step 2: Compute log-returns
            log_returns = np.log(prices / prices.shift(1)).dropna()
            
            # Step 3: Estimate μ and σ (annualized)
            mu = float(log_returns.mean() * 252)  # Annualized drift
            sigma = float(log_returns.std() * np.sqrt(252))  # Annualized volatility
            
            # Step 4: Run Monte Carlo forward simulation
            S0 = float(prices.iloc[-1])  # Current price (convert to float)
            T = forecast_days / 252  # Time in years
            N = forecast_days  # Number of steps
            M = n_simulations  # Number of paths
            dt = T / N  # Time step
            
            # Initialize paths matrix
            paths = np.zeros((N, M))
            paths[0, :] = S0
            
            # Simulate paths
            for t in range(1, N):
                z = np.random.standard_normal(M)
                paths[t, :] = paths[t-1, :] * np.exp((mu - 0.5 * sigma**2)*dt + sigma*np.sqrt(dt)*z)
            
            # Calculate final prices
            final_prices = paths[-1]
            
        # Display results
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current Price", f"${S0:.2f}")
        
        with col2:
            expected_price = np.mean(final_prices)
            change = ((expected_price - S0) / S0) * 100
            st.metric("Expected Price", f"${expected_price:.2f}", f"{change:+.2f}%")
        
        with col3:
            median_price = np.median(final_prices)
            st.metric("Median Price", f"${median_price:.2f}")
        
        with col4:
            st.metric("Annualized Volatility", f"{sigma*100:.2f}%")
        
        # Historical data chart
        st.subheader("Historical Price Data (1 Year)")
        fig1, ax1 = plt.subplots(figsize=(12, 4))
        ax1.plot(prices.index, prices.values, linewidth=2, color='#1f77b4')
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Price ($)")
        ax1.set_title(f"{ticker} Historical Price")
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)
        
        # Step 5: Visualize simulation results
        st.subheader(f"Monte Carlo Simulation Results ({n_simulations} paths)")
        
        # Plot a subset of paths
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        
        # Plot sample paths (max 100 for clarity)
        sample_size = min(100, M)
        sample_indices = np.random.choice(M, sample_size, replace=False)
        
        for idx in sample_indices:
            ax2.plot(range(N), paths[:, idx], alpha=0.1, color='gray', linewidth=0.5)
        
        # Plot mean path
        mean_path = np.mean(paths, axis=1)
        ax2.plot(range(N), mean_path, color='blue', linewidth=2, label='Mean Path')
        
        # Plot confidence interval
        lower_percentile = np.percentile(paths, lower_bound, axis=1)
        upper_percentile = np.percentile(paths, upper_bound, axis=1)
        ax2.fill_between(range(N), lower_percentile, upper_percentile, 
                          alpha=0.3, color='blue', label=f'{confidence_level}% Confidence Interval')
        
        ax2.set_xlabel("Days")
        ax2.set_ylabel("Price ($)")
        ax2.set_title(f"{ticker} Price Forecast - {forecast_days} Days")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)
        
        # Distribution of final prices
        st.subheader("Distribution of Final Prices")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig3, ax3 = plt.subplots(figsize=(10, 5))
            ax3.hist(final_prices, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            ax3.axvline(S0, color='red', linestyle='--', linewidth=2, label=f'Current Price: ${S0:.2f}')
            ax3.axvline(expected_price, color='blue', linestyle='--', linewidth=2, label=f'Expected Price: ${expected_price:.2f}')
            ax3.axvline(median_price, color='green', linestyle='--', linewidth=2, label=f'Median Price: ${median_price:.2f}')
            ax3.set_xlabel("Final Price ($)")
            ax3.set_ylabel("Frequency")
            ax3.set_title(f"Distribution of {ticker} Price After {forecast_days} Days")
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            st.pyplot(fig3)
        
        with col2:
            st.markdown("### Price Statistics")
            percentiles = [5, 25, 50, 75, 95]
            percentile_values = np.percentile(final_prices, percentiles)
            
            stats_df = pd.DataFrame({
                'Percentile': [f"{p}th" for p in percentiles],
                'Price': [f"${v:.2f}" for v in percentile_values],
                'vs Current': [f"{((v-S0)/S0)*100:+.2f}%" for v in percentile_values]
            })
            st.dataframe(stats_df, hide_index=True, use_container_width=True)
            
            # Risk metrics
            st.markdown("### Risk Metrics")
            prob_profit = (np.sum(final_prices > S0) / M) * 100
            prob_loss_10 = (np.sum(final_prices < S0 * 0.9) / M) * 100
            prob_gain_10 = (np.sum(final_prices > S0 * 1.1) / M) * 100
            
            st.metric("Probability of Profit", f"{prob_profit:.1f}%")
            st.metric("Probability of 10%+ Loss", f"{prob_loss_10:.1f}%")
            st.metric("Probability of 10%+ Gain", f"{prob_gain_10:.1f}%")
        
        # Summary statistics
        st.subheader("Simulation Summary")
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        
        with summary_col1:
            st.markdown("**Returns**")
            st.write(f"Min: ${final_prices.min():.2f} ({((final_prices.min()-S0)/S0)*100:.2f}%)")
            st.write(f"Max: ${final_prices.max():.2f} ({((final_prices.max()-S0)/S0)*100:.2f}%)")
            st.write(f"Range: ${final_prices.max() - final_prices.min():.2f}")
        
        with summary_col2:
            st.markdown("**Distribution**")
            st.write(f"Mean: ${expected_price:.2f}")
            st.write(f"Std Dev: ${final_prices.std():.2f}")
            st.write(f"Skewness: {pd.Series(final_prices).skew():.3f}")
        
        with summary_col3:
            st.markdown("**Model Parameters**")
            st.write(f"Annual Drift (μ): {mu*100:.2f}%")
            st.write(f"Annual Volatility (σ): {sigma*100:.2f}%")
            st.write(f"Time Horizon: {forecast_days} days")
        
        st.success("✅ Simulation completed successfully!")
        
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.exception(e)

else:
    st.info("👈 Configure parameters and click 'Run Simulation' to start")
    
    # Show methodology
    with st.expander("📚 Methodology"):
        st.markdown("""
        ### Monte Carlo Simulation Methodology
        
        This simulator uses **Geometric Brownian Motion (GBM)** to model stock price movements:
        
        **Steps:**
        1. **Download Historical Data**: Fetch 1 year of daily closing prices from Yahoo Finance
        2. **Calculate Log Returns**: Compute logarithmic returns between consecutive prices
        3. **Estimate Parameters**:
           - μ (drift): Annualized mean return
           - σ (volatility): Annualized standard deviation of returns
        4. **Simulate Paths**: Generate thousands of possible price paths using GBM:
           ```
           S(t+dt) = S(t) × exp[(μ - 0.5σ²)dt + σ√(dt)Z]
           ```
           where Z ~ N(0,1) is a random normal variable
        5. **Analyze Results**: Calculate statistics and visualize distribution of outcomes
        
        **Assumptions:**
        - Returns are normally distributed (log-normal prices)
        - Volatility and drift remain constant
        - No jumps or regime changes
        - Market efficiency (past performance doesn't guarantee future results)
        
        **Disclaimer**: This is for educational purposes only. Not financial advice.
        """)
    
    with st.expander("ℹ️ About S&P 500 Tickers"):
        st.markdown("""
        The dropdown includes a selection of popular S&P 500 stocks across different sectors:
        - **Technology**: AAPL, MSFT, GOOGL, NVDA, META, ADBE
        - **Financial**: JPM, V, MA, BRK.B
        - **Healthcare**: JNJ, MRK, ABBV, ABT, TMO
        - **Consumer**: WMT, COST, MCD, KO, PEP, PG, HD
        - And more...
        """)