import pandas as pd

df = pd.read_csv('results/backtest_metrics.csv')

print('=== mean RMSE across tickers (by model x moneyness) ===')
print(df.pivot_table(index='model', columns='moneyness', values='rmse', aggfunc='mean').round(4))

print('\n=== mean jump-day RMSE ===')
print(df.pivot_table(index='model', columns='moneyness', values='jump_rmse', aggfunc='mean').round(4))

print('\n=== mean turnover ===')
print(df.pivot_table(index='model', columns='moneyness', values='turnover', aggfunc='mean').round(4))

m4 = df[df.model == 'NIG LRM (P-Q Esscher)'].groupby('moneyness').rmse.mean()
m2 = df[df.model == 'NIG tangent (Q)'].groupby('moneyness').rmse.mean()
m1 = df[df.model == 'BS tangent'].groupby('moneyness').rmse.mean()
print('\n=== RMSE reduction M4 vs M2 (%) ===')
print(((1 - m4 / m2) * 100).round(2))
print('=== RMSE reduction M4 vs M1/BS (%) ===')
print(((1 - m4 / m1) * 100).round(2))

dm = pd.read_csv('results/dm_tests.csv')
sub = dm[(dm.pair == 'M4-Esscher vs M2-NIGtan') & (dm.moneyness == 'ATM')]
print('\n=== DM: M4-Esscher vs M2-NIGtan (ATM), per ticker ===')
print(sub[['ticker', 'tstat', 'pval']].round(3).to_string(index=False))

sub2 = dm[(dm.pair == 'M5-MMM vs M2-NIGtan') & (dm.moneyness == 'ATM')]
print('\n=== DM: M5-MMM vs M2-NIGtan (ATM), per ticker ===')
print(sub2[['ticker', 'tstat', 'pval']].round(3).to_string(index=False))
