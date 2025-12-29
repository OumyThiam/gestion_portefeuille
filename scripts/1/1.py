import yfinance as yf
import plotly.graph_objects as go
from plotly.offline import plot
import numpy as np
import pandas as pd
import par84
from scipy.stats import norm
import statsmodels.api as sm

images = par84.img_path+'1-'
images2 = par84.img_path+'2-'

# Tickeurs
stocks = [
    'NVDA',  # Apple Inc. - Tech (hardware & services)
    'GOOGL',  # Microsoft Corp. - Tech (software & cloud)
    'JNJ',   # Johnson & Johnson - Santé
    'LLY',   # Pfizer Inc. - Santé (pharma)
    'XOM',   # Exxon Mobil - Énergie (pétrole & gaz)
    'CVX',   # Chevron - Énergie (pétrole & gaz)
    'KO',    # Coca-Cola - Conso de base (boissons)
    'COST',   # Walmart - Conso de base / distribution
    'MCD',   # McDonald's - Conso discrétionnaire (restauration)
    'BA',    # Boeing - Industriels (aérospatial & défense)
    'FDX',   # FedEx - Industriels (transport & logistique)
    'DIS',   # Walt Disney - Communication / divertissement
    'V'      # AT&T - Télécommunications
]

bonds = ['GOVT','LQD','BND','TLT','JNK']
tickers = stocks + bonds

# Paramètres
investment = 2_000_000_000
confidence = 0.99
horizon = 10

period = '3y'
# Télécharger Nasdaq 
nasdaq = yf.download('^IXIC', period='3y', auto_adjust=True)['Close']
rm = np.log(nasdaq / nasdaq.shift(1)).dropna()

results = []

for ticker in tickers:
    try:
        df = yf.download(ticker, period='3y', auto_adjust=True)['Close']
        daily_return = np.log(df / df.shift(1)).dropna()

        if len(daily_return) == 0:
            continue

        # Volatilité journalière
        std_daily = daily_return.std()

        # VaR historique
        sorted_returns = np.sort(daily_return)
        percentile = 100 * (1 - confidence)
        var_historical = investment * abs(np.percentile(sorted_returns, percentile)) * np.sqrt(horizon)

        # VaR paramétrique
        sigma = std_daily
        z_score = norm.ppf(1 - confidence)
        var_parametric = investment * abs(z_score) * sigma * np.sqrt(horizon)

        # Beta
        combined = pd.concat([daily_return, rm], axis=1).dropna()
        cov = np.cov(combined.iloc[:,0], combined.iloc[:,1])[0][1]
        var_m = np.var(combined.iloc[:,1])
        beta = cov / var_m

        results.append({
            'Ticker': ticker,
            'Std_Daily_Returns_%': round(float(std_daily) * 100, 3),
            'VaR_Historical_M$': round(float(var_historical) / 1e6, 2),
            'VaR_Parametric_M$': round(float(var_parametric) / 1e6, 2),
            'Beta': round(float(beta), 3)
        })
    except Exception as e:
        print(f"Erreur pour {ticker}: {e}")

# DataFrame


df = pd.DataFrame(results).sort_values(by='Std_Daily_Returns_%', ascending=False).reset_index(drop=True)
df.to_csv('volatility_50_assets.csv', index=False)
print(df)
print("Exporté : volatility_50_assets.csv")


# For stocks: assign 70% weight to the standard deviation and 30% weight to the Beta. For bond ETFs:
# use only the standard deviation. Then order all assets according to this score and construct two portfolios of 25 assets each.

bond_tickers = ['GOVT','LQD','BND','TLT','JNK']
# Moyenne et écart-type STD
std_mean = df['Std_Daily_Returns_%'].mean()
std_deviation = df['Std_Daily_Returns_%'].std()

# Moyenne et écart-type Beta
beta_mean = df['Beta'].mean()
beta_deviation = df['Beta'].std()

# Score normalisé STD
df['Score_STD'] = (df['Std_Daily_Returns_%'] - std_mean) / std_deviation * 0.70

# Score normalisé Beta
df['Score_Beta'] = (df['Beta'] - beta_mean) / (beta_deviation) * 0.30

# Score final : 70/30 pour actions, STD seulement pour bonds
df['Score'] = df.apply(
    lambda row: row['Score_STD'] if row['Ticker'] in bond_tickers else row['Score_STD'] + row['Score_Beta'],
    axis=1
)

# Trier par score décroissant
df_sorted = df.sort_values(by='Score', ascending=False).reset_index(drop=True)

# Créer les deux portefeuilles de 25 actifs chacun
portfolio_1 = df_sorted.iloc[:9]
portfolio_2 = df_sorted.iloc[9:18]

print(portfolio_1)


# 5. Plot the portfolio assets on a base 100 chart
portfolio_tickers = portfolio_1['Ticker'].tolist()
prices = yf.download(portfolio_tickers, period='3y', auto_adjust=True)['Close']

base100 = prices / prices.iloc[0] * 100

fig = go.Figure(layout=par84.layout)

for ticker in portfolio_tickers:
    fig.add_scatter(x=base100.index, y=base100[ticker], name=ticker)

plot(fig, filename=images+'assets1.html', config=par84.config, auto_open=False)
#portefolio 2
portfolio_tickers2 = portfolio_2['Ticker'].tolist()
prices = yf.download(portfolio_tickers2, period='3y', auto_adjust=True)['Close']

base100p2 = prices / prices.iloc[0] * 100

fig = go.Figure(layout=par84.layout)

for ticker in portfolio_tickers2:
    fig.add_scatter(x=base100p2.index, y=base100p2[ticker], name=ticker)

plot(fig, filename=images2+'assets2.html', config=par84.config, auto_open=False)


#6.Plot the logarithmic daily returns of each asset.
# Portfolio 1
prices1 = yf.download(portfolio_tickers, period='3y', auto_adjust=True)['Close']
log_returns1 = np.log(prices1 / prices1.shift(1)).dropna()

fig1 = go.Figure(layout=par84.layout)
for ticker in portfolio_tickers:
    fig1.add_scatter(x=log_returns1.index, y=log_returns1[ticker], name=ticker)

plot(fig1, filename=images+'logarithmic_daily1.html', config=par84.config, auto_open=False)

# Portfolio 2
prices2 = yf.download(portfolio_tickers2, period='3y', auto_adjust=True)['Close']
log_returns2 = np.log(prices2 / prices2.shift(1)).dropna()

fig2 = go.Figure(layout=par84.layout)
for ticker in portfolio_tickers2:
    fig2.add_scatter(x=log_returns2.index, y=log_returns2[ticker], name=ticker)

plot(fig2, filename=images+'logarithmic_daily2.html', config=par84.config, auto_open=False)

#7.Perform a Markowitz-Sharpe analysis.


def markowitz_analysis(log_returns, tickers, num_portfolios=10000):
    # Taux sans risque dynamique
    rf_series = yf.Ticker('^IRX').history(period='3y')['Close']
    rf = rf_series.mean() / 100.0  

    
    # Annualisation
    mean_returns = log_returns.mean() * 252
    cov_matrix = log_returns.cov() * 252
    
    # Simulation de portefeuilles
    results = np.zeros((num_portfolios, 3))
    weights_list = []
    
    np.random.seed(42)
    for i in range(num_portfolios):
        weights = np.random.random(len(tickers))
        #normalisation par la somme des poids pour avoir une somme = 1
        weights /= np.sum(weights)
        
        port_return = float(weights @ mean_returns)
        port_volatility = float(np.sqrt(weights @ cov_matrix @ weights))
        sharpe_ratio = (port_return - rf) / port_volatility
        
        results[i] = [port_return, port_volatility, sharpe_ratio]
        #Liste des poids
        weights_list.append(weights)
    
    # DataFrame des résultats
    results_df = pd.DataFrame(results, columns=['Return', 'Volatility', 'Sharpe Ratio'])
    
    # Portefeuille optimal
    max_idx = results_df['Sharpe Ratio'].idxmax()
    best_weights = pd.Series(weights_list[max_idx], index=tickers)
    
    return results_df, best_weights, rf

# Portfolio 1
results1, best_weights1, rf1 = markowitz_analysis(log_returns1, portfolio_tickers)
print(f"Portfolio 1 - Taux sans risque : {rf1:.2%}")
print("Meilleurs poids :")
print(best_weights1.map(lambda x: f"{x:.2%}"))
print("resultat---------------------",results1)

fig = go.Figure(layout=par84.layout)
fig.add_pie(labels=best_weights1.index, values=best_weights1.map(lambda x: float(x)), hole=.5, textposition='inside', textinfo='label+percent', marker=dict(colors=[par84.layout.colorway[portfolio_tickers.index(s) % len(par84.layout.colorway)] for s in portfolio_tickers]))
fig.update_layout(title_text='Optimal Portfolio Asset Allocation', showlegend=True)
plot(fig, filename=images+'marco.html', config=par84.config, auto_open=False)

# Portfolio 2
results2, best_weights2, rf2 = markowitz_analysis(log_returns2, portfolio_tickers2)
print(f"Portfolio 2 - Taux sans risque : {rf2:.2%}")
print("Meilleurs poids :")
print(best_weights2.map(lambda x: f"{x:.2%}"))

fig = go.Figure(layout=par84.layout)
fig.add_pie(labels=best_weights2.index, values=best_weights2.map(lambda x: float(x)), hole=.5, textposition='inside', textinfo='label+percent', marker=dict(colors=[par84.layout.colorway[portfolio_tickers2.index(s) % len(par84.layout.colorway)] for s in portfolio_tickers2]))
fig.update_layout(title_text='Optimal Portfolio Asset Allocation', showlegend=True)
plot(fig, filename=images+'marco2.html', config=par84.config, auto_open=False)


def markowitz_full_analysis(log_returns, tickers, rf, cov_matrix, results, best_weights, images_path, layout, config, file_prefix):

    # 1. Rendement et volatilité optimaux
    max_idx = results['Sharpe Ratio'].idxmax()
    optimal_return = results.loc[max_idx, 'Return']
    optimal_volatility = results.loc[max_idx, 'Volatility']

    print(f"\n==== Optimal return ====")
    print(f"{optimal_return:.2%}")
    print(f"\n==== Optimal volatility ====")
    print(f"{optimal_volatility:.2%}")

    # 2. Capital Market Line
    cml_x = np.linspace(0, max(results['Volatility']), 100)
    cml_y = rf + (optimal_return - rf) / optimal_volatility * cml_x

    # 3. Poids optimaux en texte
    optimal_weights_text = [f'{tickers[i]}: {best_weights[i]:.2%}' for i in range(len(tickers))]
    optimal_weights_string = ', '.join(optimal_weights_text)

    # 4. Graphique frontière efficiente
    fig = go.Figure(layout=layout)
    fig.add_scatter(
        x=results['Volatility'], y=results['Return'],
        marker=dict(color=(results['Return'] - rf)/results['Volatility'],
                    showscale=True, colorscale="viridis", colorbar=dict(title="Sharpe Ratio")),
        mode='markers',
        text=[str(tickers) for _ in range(len(results))]
    )
    fig.add_scatter(x=[optimal_volatility], y=[optimal_return], mode='markers',
                    marker=dict(color='greenyellow'), text=optimal_weights_string)
    fig.add_scatter(x=cml_x, y=cml_y, mode='lines', line=dict(color='red', dash='dash'))
    fig.update_layout(title=f'Efficient Frontier - {file_prefix}', xaxis_title='Volatility', yaxis_title='Return')
    plot(fig, filename=f"{images_path}{file_prefix}_efficient_frontier.html", config=config, auto_open=False)

    # 5. Contribution au risque
    w_best = pd.Series(best_weights, index=tickers)
    marginal_contribution = cov_matrix @ w_best
    risk_contribution = w_best * marginal_contribution
    percent_contribution = risk_contribution / (optimal_volatility**2)

    fig_risk = go.Figure(layout=layout)
    fig_risk.add_bar(x=tickers, y=percent_contribution.values, name='Risk Contribution')
    fig_risk.update_layout(title='Contribution to Portfolio Risk', xaxis_title='Assets', yaxis_title='Percentage of Total Risk')
    plot(fig_risk, filename=f"{images_path}{file_prefix}_risk_contribution.html", config=config, auto_open=False)

    # 6. Tableau des contributions
    risk_contrib_table = pd.DataFrame({
        'Asset': tickers,
        'Weight': w_best.values,
        'Risk Contribution': percent_contribution.values
    })
    risk_contrib_table['Weight'] = risk_contrib_table['Weight'].map(lambda x: f"{x:.2%}")
    risk_contrib_table['Risk Contribution'] = risk_contrib_table['Risk Contribution'].map(lambda x: f"{x:.2%}")
    print(f"\n==== Contribution to risk ====")
    print(risk_contrib_table)

    return risk_contrib_table

# Portfolio 1
cov_matrix1 = log_returns1.cov() * 252
markowitz_full_analysis(log_returns1, portfolio_tickers, rf1, cov_matrix1, results1, best_weights1, images, par84.layout, par84.config, "portfolio1")

# Portfolio 2
cov_matrix2 = log_returns2.cov() * 252
markowitz_full_analysis(log_returns2, portfolio_tickers2, rf2, cov_matrix2, results2, best_weights2, images, par84.layout, par84.config, "portfolio2")



#8 Choose a relevant benchmark, then compute the beta and the alpha of your portfolio

benchmark_prices = yf.download('^IXIC', period='3y', auto_adjust=True)['Close']
benchmark_returns = np.log(benchmark_prices / benchmark_prices.shift(1)).dropna()

portfolio_returns1 = log_returns1.dot(best_weights1)  # Portfolio 1
portfolio_returns2 = log_returns2.dot(best_weights2)  # Portfolio 2
   


# Portfolio 1
X = sm.add_constant(benchmark_returns) 
model1 = sm.OLS(portfolio_returns1, X).fit()
alpha1, beta1 = model1.params

# Portfolio 2
model2 = sm.OLS(portfolio_returns2, X).fit()
alpha2, beta2 = model2.params

print(f"Portfolio 1: Alpha={alpha1:.6f}, Beta={beta1:.3f}")
print(f"Portfolio 2: Alpha={alpha2:.6f}, Beta={beta2:.3f}")


#9. Calculate the VaR of your portfolio for an investment of $2 billions, on 10 days, with a confidence level of 99% ? Plot the VaR over the stated time horizon


vol_daily1 = portfolio_returns1.std() / np.sqrt(252)
vol_daily2 = portfolio_returns2.std() / np.sqrt(252)
var1 = investment * vol_daily1 * np.sqrt(horizon) * norm.ppf(1 - confidence)
var2 = investment * vol_daily2 * np.sqrt(horizon) * norm.ppf(1 - confidence)
print(f"Portfolio 1 VaR (M$): {var1/1e6:.2f}")
print(f"Portfolio 2 VaR (M$): {var2/1e6:.2f}")
# Plot VaR over time horizon
time_horizon = np.arange(1, horizon + 1)
var1_over_time = investment * vol_daily1 * np.sqrt(time_horizon) * norm.ppf(1 - confidence)
var2_over_time = investment * vol_daily2 * np.sqrt(time_horizon) * norm.ppf(1 - confidence)     
fig_var = go.Figure(layout=par84.layout)
fig_var.add_scatter(x=time_horizon, y=var1_over_time / 1e6, mode='lines+markers', name='Portfolio 1 VaR (M$)')
fig_var.add_scatter(x=time_horizon, y=var2_over_time / 1e6, mode='lines+markers', name='Portfolio 2 VaR (M$)')
fig_var.update_layout(title='Value at Risk (VaR) over Time Horizon', xaxis_title='Time Horizon (Days)', yaxis_title='VaR (Million $)')
plot(fig_var, filename=images+'var_over_time.html', config=par84.config, auto_open=False)


#10. Find news related to the top 3 companies in your portfolio and report it in the analytics folder
top3_portfolio1 = best_weights1.sort_values(ascending=False).head(3)
top3_portfolio2 = best_weights2.sort_values(ascending=False).head(3)
print("Top 3 companies in Portfolio 1:")
print(top3_portfolio1.map(lambda x: f"{x:.2%}"))
print("Top 3 companies in Portfolio 2:")
print(top3_portfolio2.map(lambda x: f"{x:.2%}"))

# ------------------------------------------------------------
# Objectif : Calculer le ratio d'endettement moyen des 3
# entreprises avec la plus grande capitalisation dans le portefeuille.
# ------------------------------------------------------------



# 1. Définir les tickers et leurs poids
tickers = ['AMZN', 'NFLX', 'PYPL']
weights = [0.0869, 0.0823, 0.0746]

# 2. Initialiser les variables
debt = 0
market_caps = 0

# 3. Boucle pour récupérer les données
for ticker, weight in zip(tickers, weights):
    stock = yf.Ticker(ticker)
    
    # Afficher le bilan pour debug
    print(f"\nBilan pour {ticker}:\n", stock.balance_sheet)
    
    # Vérifier si 'Total Debt' existe
    if 'Total Debt' in stock.balance_sheet.index:
        total_debt = stock.balance_sheet.loc['Total Debt'].iloc[0]
    else:
        total_debt = 0  # Si pas de dette, on met 0
    
    # Market Cap
    market_cap = stock.info.get('marketCap', 0)
    
    # Ajouter pondéré
    debt += weight * total_debt
    market_caps += weight * market_cap

# 4. Calcul du ratio d'endettement moyen pondéré
debt_to_equity_ratio = (debt / (debt + market_caps)) * 100
print(f"\n Ratio d'endettement moyen pondéré des 3 entreprises pour velocity: {debt_to_equity_ratio:.2f}%")


# ------------------------------------------------------------portfolio 2
#  Définir les tickers et leurs poids
tickers2 = ['MRK', 'NFLX', 'UPS']
weights2 = [0.1009, 0.1003, 0.1003]


#  Initialiser les variables
debt2 = 0
market_caps2 = 0

#  Boucle pour récupérer les données
for ticker, weight in zip(tickers2, weights2):
    stock = yf.Ticker(ticker)
    
    # Afficher le bilan pour debug
    print(f"\nBilan pour {ticker}:\n", stock.balance_sheet)
    
    # Vérifier si 'Total Debt' existe
    if 'Total Debt' in stock.balance_sheet.index:
        total_debt = stock.balance_sheet.loc['Total Debt'].iloc[0]
    else:
        total_debt = 0  # Si pas de dette, on met 0
    
    # Market Cap
    market_cap = stock.info.get('marketCap', 0)
    
    # Ajouter pondéré
    debt += weight * total_debt
    market_caps += weight * market_cap

# Calcul du ratio d'endettement moyen pondéré
debt_to_equity_ratio = (debt / (debt + market_caps)) * 100
print(f"\n Ratio d'endettement moyen pondéré des 3 entreprises : {debt_to_equity_ratio:.2f}%")

#sharpe Ratio
sharpe_ratio1 = (results1['Return'] - rf1) / results1['Volatility']
sharpe_ratio2 = (results2['Return'] - rf2) / results2['Volatility']

print("\n==== Sharpe Ratios Maximaux ====",results1)
print('Sharpe Ratio Portfolio 1:', sharpe_ratio1.max())
print('Sharpe Ratio Portfolio 2:', sharpe_ratio2.max()) 
print("\n===============================\n")

