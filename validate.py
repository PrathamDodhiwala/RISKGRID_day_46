from main import *
rows=[]
def check(group,actual,expected):
 a=np.asarray(actual);b=np.asarray(expected); ok=np.isclose(a,b,rtol=1e-8,atol=1e-7);rows.append([group,int(ok.sum()),int(ok.size),float(np.max(np.abs(a-b)))])
for s,w in W.iterrows():
 r=X@w.values; h=read('expected_historical_var').query('strategy==@s'); out=[]
 for _,x in h.iterrows():
  l=1-np.lib.stride_tricks.sliding_window_view(1+r[-int(x.window):],int(x.horizon)).prod(1); v,e=risk(l,x.confidence);out.append([v,e,v*1e6,e*1e6])
 check(s+' historical VaR/ES',out,h[['var','es','var_inr','es_inr']])
 d=read('expected_portfolio_pnl').query('strategy==@s'); wealth=1e6*np.cumprod(1+r);opening=np.r_[1e6,wealth[:-1]];peak=np.maximum.accumulate(np.r_[1e6,wealth])[1:];check(s+' ledger',np.column_stack([r,opening,opening*r,wealth,peak,wealth/peak-1]),d[['return','opening_inr','pnl_inr','closing_inr','peak_inr','drawdown']]);
 a=read('expected_risk_contributions').query('strategy==@s');check(s+' risk attribution',w.values*(C@w.values)/np.sqrt(w.values@C@w.values)*np.sqrt(252),a.component_annual_vol)
 check(s+' weight sum',[w.sum()],[1])
pd.DataFrame(rows,columns=['check','passed','total','max_abs_error']).to_csv(P/'validation.csv',index=False)
print(pd.DataFrame(rows));print(sum(x[1] for x in rows),sum(x[2] for x in rows))
