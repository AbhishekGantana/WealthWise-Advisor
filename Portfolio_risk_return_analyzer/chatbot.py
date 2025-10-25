import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from io import BytesIO
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# Set page config
st.set_page_config(page_title="WealthWise Advisor", page_icon="💰", layout="wide")

# Title
st.title("💰 WealthWise Advisor")
st.subheader("AI-Powered Portfolio Risk & Return Analysis")

# Load data
@st.cache_data
def load_data():
    client_df = pd.read_csv('client_profile.csv')
    portfolio_df = pd.read_csv('portfolio_data.csv')
    return client_df, portfolio_df

client_df, portfolio_df = load_data()

# Financial calculation functions
def fetch_historical_data(ticker, start_date):
    """Fetch historical price data for a ticker"""
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(start=start_date, end=datetime.now())
        return hist
    except:
        return None

def calculate_returns(current_price, purchase_price):
    """Calculate total return percentage"""
    return ((current_price - purchase_price) / purchase_price) * 100

def calculate_annualized_return(current_value, initial_value, years):
    """Calculate CAGR"""
    if years == 0:
        return 0
    return (((current_value / initial_value) ** (1 / years)) - 1) * 100

def calculate_volatility(returns):
    """Calculate standard deviation (volatility)"""
    return np.std(returns) * np.sqrt(252) * 100  # Annualized

def calculate_sharpe_ratio(portfolio_return, volatility, risk_free_rate=6.5):
    """Calculate Sharpe Ratio"""
    if volatility == 0:
        return 0
    return (portfolio_return - risk_free_rate) / volatility

def calculate_beta(asset_returns, market_returns):
    """Calculate Beta"""
    covariance = np.cov(asset_returns, market_returns)[0][1]
    market_variance = np.var(market_returns)
    return covariance / market_variance if market_variance != 0 else 0

def calculate_max_drawdown(prices):
    """Calculate maximum drawdown"""
    peak = prices.expanding(min_periods=1).max()
    drawdown = (prices - peak) / peak
    return drawdown.min() * 100

def calculate_var(returns, confidence=0.95):
    """Calculate Value at Risk"""
    return np.percentile(returns, (1 - confidence) * 100)

# Visualization functions (moved outside analyze_portfolio)
def create_allocation_chart(asset_details):
    """Create pie chart for portfolio allocation"""
    df = pd.DataFrame(asset_details)
    fig = px.pie(df, values='current_value', names='name', 
                 title='Portfolio Allocation by Asset',
                 hole=0.4)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig

def create_sector_allocation_chart(asset_details):
    """Create pie chart for sector allocation"""
    df = pd.DataFrame(asset_details)
    sector_allocation = df.groupby('sector')['current_value'].sum().reset_index()
    fig = px.pie(sector_allocation, values='current_value', names='sector',
                 title='Portfolio Allocation by Sector',
                 hole=0.4)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig

def create_returns_chart(asset_details):
    """Create bar chart for asset returns"""
    df = pd.DataFrame(asset_details)
    df = df.sort_values('return_pct', ascending=True)
    
    colors = ['red' if x < 0 else 'green' for x in df['return_pct']]
    
    fig = go.Figure(data=[
        go.Bar(x=df['return_pct'], y=df['name'], 
               orientation='h',
               marker_color=colors,
               text=df['return_pct'].round(2),
               textposition='outside')
    ])
    
    fig.update_layout(
        title='Asset Returns (%)',
        xaxis_title='Return (%)',
        yaxis_title='Asset',
        height=400
    )
    return fig

def create_risk_return_scatter(asset_details):
    """Create scatter plot for risk vs return"""
    df = pd.DataFrame(asset_details)
    
    fig = px.scatter(df, x='volatility', y='return_pct', 
                     size='current_value', color='sector',
                     hover_data=['name', 'beta'],
                     title='Risk vs Return Analysis',
                     labels={'volatility': 'Volatility (Risk) %', 
                            'return_pct': 'Return %'})
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(height=500)
    return fig

def analyze_portfolio(client_id, client_df, portfolio_df):
    """Main portfolio analysis function"""
    # Get client and portfolio data
    client_info = client_df[client_df['client_id'] == client_id].iloc[0]
    holdings = portfolio_df[portfolio_df['client_id'] == client_id]
    
    results = {
        'total_current_value': 0,
        'total_invested': 0,
        'total_return_pct': 0,
        'annualized_return': 0,
        'portfolio_volatility': 0,
        'sharpe_ratio': 0,
        'max_drawdown': 0,
        'var_95': 0,
        'asset_details': []
    }
    
    portfolio_returns = []
    total_current = 0
    total_invested = holdings['amount_invested'].sum()
    
    # Fetch Nifty 50 as benchmark
    nifty = yf.Ticker("^NSEI")
    nifty_hist = nifty.history(start=holdings['purchase_date'].min(), end=datetime.now())
    market_returns = nifty_hist['Close'].pct_change().dropna()
    
    for idx, row in holdings.iterrows():
        ticker = row['asset_ticker']
        purchase_date = row['purchase_date']
        amount_invested = row['amount_invested']
        
        # Fetch historical data
        hist_data = fetch_historical_data(ticker, purchase_date)
        
        if hist_data is not None and len(hist_data) > 0:
            # Get current price
            current_price = hist_data['Close'].iloc[-1]
            purchase_price = hist_data['Close'].iloc[0]
            
            # Calculate current value
            current_value = (current_price / purchase_price) * amount_invested
            total_current += current_value
            
            # Calculate returns
            asset_return = calculate_returns(current_price, purchase_price)
            
            # Calculate holding period
            days_held = (datetime.now() - pd.to_datetime(purchase_date)).days
            years_held = days_held / 365.25
            
            # Daily returns for volatility
            daily_returns = hist_data['Close'].pct_change().dropna()
            portfolio_returns.extend(daily_returns.tolist())
            
            # Asset volatility
            asset_volatility = calculate_volatility(daily_returns)
            
            # Beta calculation
            if len(daily_returns) > 1 and len(market_returns) > 1:
                # Align the returns
                min_len = min(len(daily_returns), len(market_returns))
                asset_beta = calculate_beta(daily_returns.iloc[-min_len:].values, 
                                           market_returns.iloc[-min_len:].values)
            else:
                asset_beta = 1.0
            
            # Max drawdown
            asset_max_dd = calculate_max_drawdown(hist_data['Close'])
            
            results['asset_details'].append({
                'name': row['asset_name'],
                'ticker': ticker,
                'sector': row['sector'],
                'invested': amount_invested,
                'current_value': current_value,
                'return_pct': asset_return,
                'volatility': asset_volatility,
                'beta': asset_beta,
                'max_drawdown': asset_max_dd
            })
    
    # Portfolio-level metrics
    results['total_current_value'] = total_current
    results['total_invested'] = total_invested
    results['total_return_pct'] = ((total_current - total_invested) / total_invested) * 100
    
    # Calculate portfolio holding period (weighted average)
    avg_days = np.mean([(datetime.now() - pd.to_datetime(d)).days for d in holdings['purchase_date']])
    avg_years = avg_days / 365.25
    
    results['annualized_return'] = calculate_annualized_return(total_current, total_invested, avg_years)
    
    if len(portfolio_returns) > 0:
        results['portfolio_volatility'] = calculate_volatility(pd.Series(portfolio_returns))
        results['sharpe_ratio'] = calculate_sharpe_ratio(results['annualized_return'], 
                                                         results['portfolio_volatility'])
        results['var_95'] = calculate_var(portfolio_returns) * 100
        
        # Portfolio max drawdown (approximate)
        results['max_drawdown'] = np.mean([a['max_drawdown'] for a in results['asset_details']])
    
    return results

# Export functions
def export_to_csv(analysis, client_info):
    """Export analysis to CSV"""
    # Create summary data
    summary_data = {
        'Metric': [
            'Client ID', 'Age', 'Risk Tolerance', 'Investment Horizon',
            'Total Invested', 'Current Value', 'Total Return %', 
            'Annualized Return %', 'Target Return %',
            'Portfolio Volatility %', 'Sharpe Ratio', 
            'Max Drawdown %', 'VaR (95%) %'
        ],
        'Value': [
            client_info['client_id'], client_info['age'], 
            client_info['risk_tolerance'], f"{client_info['investment_horizon_years']} years",
            f"₹{analysis['total_invested']:,.2f}",
            f"₹{analysis['total_current_value']:,.2f}",
            f"{analysis['total_return_pct']:.2f}",
            f"{analysis['annualized_return']:.2f}",
            f"{client_info['target_return']}",
            f"{analysis['portfolio_volatility']:.2f}",
            f"{analysis['sharpe_ratio']:.2f}",
            f"{analysis['max_drawdown']:.2f}",
            f"{analysis['var_95']:.2f}"
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    asset_df = pd.DataFrame(analysis['asset_details'])
    
    # Create BytesIO buffer
    output = BytesIO()
    
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        asset_df.to_excel(writer, sheet_name='Asset Details', index=False)
    
    output.seek(0)
    return output

def export_to_pdf(analysis, client_info):
    """Export analysis to PDF"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    story = []
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    # Title
    title = Paragraph("WealthWise Advisor - Portfolio Analysis Report", title_style)
    story.append(title)
    story.append(Spacer(1, 0.2*inch))
    
    # Report date
    report_date = Paragraph(f"<b>Report Generated:</b> {datetime.now().strftime('%B %d, %Y')}", styles['Normal'])
    story.append(report_date)
    story.append(Spacer(1, 0.3*inch))
    
    # Client Profile Section
    story.append(Paragraph("Client Profile", heading_style))
    client_data = [
        ['Client ID', client_info['client_id']],
        ['Age', f"{client_info['age']} years"],
        ['Risk Tolerance', client_info['risk_tolerance']],
        ['Investment Horizon', f"{client_info['investment_horizon_years']} years"],
        ['Target Return', f"{client_info['target_return']}%"],
        ['Emergency Fund', client_info['existing_emergency_fund']]
    ]
    
    client_table = Table(client_data, colWidths=[2.5*inch, 3*inch])
    client_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8f4f8')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(client_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Portfolio Summary Section
    story.append(Paragraph("Portfolio Summary", heading_style))
    portfolio_data = [
        ['Metric', 'Value'],
        ['Total Invested', f"₹{analysis['total_invested']:,.2f}"],
        ['Current Value', f"₹{analysis['total_current_value']:,.2f}"],
        ['Total Return', f"{analysis['total_return_pct']:.2f}%"],
        ['Annualized Return', f"{analysis['annualized_return']:.2f}%"],
        ['Portfolio Volatility', f"{analysis['portfolio_volatility']:.2f}%"],
        ['Sharpe Ratio', f"{analysis['sharpe_ratio']:.2f}"],
        ['Max Drawdown', f"{analysis['max_drawdown']:.2f}%"],
        ['VaR (95%)', f"{analysis['var_95']:.2f}%"]
    ]
    
    portfolio_table = Table(portfolio_data, colWidths=[2.5*inch, 3*inch])
    portfolio_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')])
    ]))
    story.append(portfolio_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Asset Details Section
    story.append(PageBreak())
    story.append(Paragraph("Asset-wise Performance", heading_style))
    
    asset_data = [['Asset', 'Sector', 'Invested', 'Current Value', 'Return %', 'Volatility %', 'Beta']]
    for asset in analysis['asset_details']:
        asset_data.append([
            asset['name'][:20],  # Truncate long names
            asset['sector'][:15],
            f"₹{asset['invested']:,.0f}",
            f"₹{asset['current_value']:,.0f}",
            f"{asset['return_pct']:.1f}%",
            f"{asset['volatility']:.1f}%",
            f"{asset['beta']:.2f}"
        ])
    
    asset_table = Table(asset_data, colWidths=[1.3*inch, 1*inch, 1*inch, 1.2*inch, 0.8*inch, 0.9*inch, 0.6*inch])
    asset_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')])
    ]))
    story.append(asset_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Recommendations
    story.append(Paragraph("Recommendations", heading_style))
    recommendations = []
    
    if analysis['annualized_return'] < client_info['target_return']:
        recommendations.append(f"• Your portfolio return ({analysis['annualized_return']:.2f}%) is below your target ({client_info['target_return']}%). Consider rebalancing.")
    else:
        recommendations.append(f"• Great! Your portfolio is meeting your target return of {client_info['target_return']}%")
    
    if analysis['sharpe_ratio'] < 1:
        recommendations.append("• Your risk-adjusted returns (Sharpe Ratio) are below 1. Consider diversifying into less volatile assets.")
    elif analysis['sharpe_ratio'] > 2:
        recommendations.append("• Excellent risk-adjusted returns! Your portfolio is well-optimized.")
    
    if client_info['risk_tolerance'] == 'Conservative' and analysis['portfolio_volatility'] > 15:
        recommendations.append("• Your portfolio volatility is high for a conservative investor. Consider adding bonds or stable assets.")
    elif client_info['risk_tolerance'] == 'Aggressive' and analysis['portfolio_volatility'] < 10:
        recommendations.append("• Your portfolio seems conservative for your aggressive risk profile. You could explore growth stocks.")
    
    for rec in recommendations:
        story.append(Paragraph(rec, styles['Normal']))
        story.append(Spacer(1, 0.1*inch))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer

# Chat interface
st.write("---")
st.write("### 💬 Chat with WealthWise")

# Input client ID
client_id = st.text_input("Enter your Client ID (e.g., C001):", "")

if st.button("Analyze My Portfolio"):
    if client_id:
        # Check if client exists
        if client_id in client_df['client_id'].values:
            st.success(f"✅ Client {client_id} found! Analyzing your portfolio...")
            
            # Get client info
            client_info = client_df[client_df['client_id'] == client_id].iloc[0]
            
            # Display client profile
            st.write("### 👤 Your Profile")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Age", f"{client_info['age']} years")
                st.metric("Risk Tolerance", client_info['risk_tolerance'])
            with col2:
                st.metric("Investment Horizon", f"{client_info['investment_horizon_years']} years")
                st.metric("Target Return", f"{client_info['target_return']}%")
            with col3:
                st.metric("Total Portfolio", f"₹{client_info['total_portfolio_value']:,.0f}")
                st.metric("Emergency Fund", client_info['existing_emergency_fund'])
            
            # Get portfolio holdings
            holdings = portfolio_df[portfolio_df['client_id'] == client_id]
            
            st.write("### 📊 Your Holdings")
            st.dataframe(holdings[['asset_name', 'asset_type', 'sector', 'amount_invested', 'purchase_date']], 
                        use_container_width=True)
            
            # Run analysis
            with st.spinner("🔄 Analyzing your portfolio..."):
                analysis = analyze_portfolio(client_id, client_df, portfolio_df)
            
            # Display results
            st.write("### 📈 Portfolio Analysis Results")
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Current Value", f"₹{analysis['total_current_value']:,.0f}")
                st.metric("Total Return", f"{analysis['total_return_pct']:.2f}%")
            with col2:
                st.metric("Annualized Return", f"{analysis['annualized_return']:.2f}%")
                st.metric("Target Return", f"{client_info['target_return']}%")
            with col3:
                st.metric("Portfolio Volatility", f"{analysis['portfolio_volatility']:.2f}%")
                st.metric("Sharpe Ratio", f"{analysis['sharpe_ratio']:.2f}")
            with col4:
                st.metric("Max Drawdown", f"{analysis['max_drawdown']:.2f}%")
                st.metric("VaR (95%)", f"{analysis['var_95']:.2f}%")
            
            # Download buttons
            st.write("---")
            st.write("### 📥 Download Reports")
            col1, col2 = st.columns(2)
            
            with col1:
                csv_data = export_to_csv(analysis, client_info)
                st.download_button(
                    label="📊 Download Excel Report",
                    data=csv_data,
                    file_name=f"portfolio_analysis_{client_id}_{datetime.now().strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
            
            with col2:
                pdf_data = export_to_pdf(analysis, client_info)
                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_data,
                    file_name=f"portfolio_analysis_{client_id}_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf"
                )
            
            # Asset-wise details
            st.write("### 📋 Asset-wise Performance")
            asset_df = pd.DataFrame(analysis['asset_details'])
            st.dataframe(asset_df, use_container_width=True)
            
            # Visualizations
            st.write("### 📊 Portfolio Visualizations")
            
            # Row 1: Allocation charts
            col1, col2 = st.columns(2)
            with col1:
                fig_allocation = create_allocation_chart(analysis['asset_details'])
                st.plotly_chart(fig_allocation, use_container_width=True)
            
            with col2:
                fig_sector = create_sector_allocation_chart(analysis['asset_details'])
                st.plotly_chart(fig_sector, use_container_width=True)
            
            # Row 2: Returns and Risk-Return
            col1, col2 = st.columns(2)
            with col1:
                fig_returns = create_returns_chart(analysis['asset_details'])
                st.plotly_chart(fig_returns, use_container_width=True)
            
            with col2:
                fig_risk_return = create_risk_return_scatter(analysis['asset_details'])
                st.plotly_chart(fig_risk_return, use_container_width=True)
            
            # Recommendations
            st.write("### 💡 Recommendations")
            
            if analysis['annualized_return'] < client_info['target_return']:
                st.warning(f"⚠️ Your portfolio return ({analysis['annualized_return']:.2f}%) is below your target ({client_info['target_return']}%). Consider rebalancing.")
            else:
                st.success(f"✅ Great! Your portfolio is meeting your target return of {client_info['target_return']}%")
            
            if analysis['sharpe_ratio'] < 1:
                st.info("📊 Your risk-adjusted returns (Sharpe Ratio) are below 1. Consider diversifying into less volatile assets.")
            elif analysis['sharpe_ratio'] > 2:
                st.success("🎯 Excellent risk-adjusted returns! Your portfolio is well-optimized.")
            
            if client_info['risk_tolerance'] == 'Conservative' and analysis['portfolio_volatility'] > 15:
                st.warning("⚠️ Your portfolio volatility is high for a conservative investor. Consider adding bonds or stable assets.")
            elif client_info['risk_tolerance'] == 'Aggressive' and analysis['portfolio_volatility'] < 10:
                st.info("📈 Your portfolio seems conservative for your aggressive risk profile. You could explore growth stocks.")
            
        else:
            st.error("❌ Client ID not found. Please check and try again.")
    else:
        st.warning("⚠️ Please enter a Client ID")

# Footer
st.write("---")
st.caption("WealthWise Advisor - Your Personal Investment Analysis Assistant")