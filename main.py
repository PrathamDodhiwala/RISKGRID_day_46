from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm,t
from fastapi import FastAPI,HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
P=Path(__file__).resolve().parents[1]; D=P/'reference'; app=FastAPI(title='RISKGRID')
def read(n):return pd.read_csv(D/(n+'.csv'))
R=read('asset_returns').pivot(index='trading_date',columns='asset_id',values='daily_return').dropna(); ids=R.columns; X=R.values; W=read('portfolio_weights').pivot(index='strategy',columns='asset_id',values='weight').reindex(columns=ids); W=W.loc[['Equal weight','Global minimum variance','Maximum Sharpe','Risk parity']]; C=read('covariance_matrix').set_index('asset_id').loc[ids,ids].values; sectors=read('investment_universe').set_index('asset_id').loc[ids,'sector'].values

def tail(l,c):
 l=np.sort(l)[::-1]; k=len(l)*(1-c); j=int(k); return float((l[:j].sum()+(k-j)*l[j])/k)
def risk(l,c):return float(np.quantile(l,c)),tail(l,c)
def par(s,c,dist):
 if dist=='normal': z=norm.ppf(c); e=norm.pdf(z)/(1-c)
 else:
  q=t.ppf(c,6); f=np.sqrt(4/6); z=q*f; e=f*(6+q*q)/5*t.pdf(q,6)/(1-c)
 return float(s*z),float(s*e)
def records(d):return d.astype(object).where(pd.notna(d),None).to_dict('records')
class Request(BaseModel):
 strategy:str='Global minimum variance'; value:float=1000000; confidence:float=.975; horizon:int=20; window:int=252; method:str='historical'; paths:int=50000; seed:int=46026

def simulate(q):
 if q.strategy not in W.index or not 0<q.value<=1e12 or q.confidence not in [.9,.95,.975,.99] or q.horizon not in [1,5,10,20] or q.window not in [60,125,252,500] or q.method not in ['historical','normal','student_t','joint_bootstrap','block_bootstrap'] or not 1000<=q.paths<=50000 or not 0<=q.seed<2**32:raise HTTPException(400,'Invalid simulation settings')
 w=W.loc[q.strategy].values;r=X@w; rng=np.random.default_rng(q.seed); fan=None
 if q.method=='historical': loss=1-np.lib.stride_tricks.sliding_window_view(1+r[-q.window:],q.horizon).prod(1)
 else:
  if q.method in ['normal','student_t']:
   z=rng.normal(size=(q.paths,q.horizon))*np.sqrt(w@C@w)
   if q.method=='student_t':z*=np.sqrt(4/rng.chisquare(6,size=z.shape))
   if (z<=-1).any():raise HTTPException(400,'Simulated portfolio return below -100%; choose another seed or model')
  elif q.method=='joint_bootstrap':z=r[rng.integers(len(r),size=(q.paths,q.horizon))]
  else:
   blocks=(q.horizon+4)//5; z=r[(rng.integers(len(r)-4,size=(q.paths,blocks,1))+np.arange(5)).reshape(q.paths,-1)[:,:q.horizon]]
  wealth=np.column_stack([np.ones(q.paths),np.cumprod(1+z,axis=1)]); loss=1-wealth[:,-1]; fan=(np.quantile(wealth,[.05,.5,.95],axis=0)*q.value).tolist()
 v,e=risk(loss,q.confidence); counts,edges=np.histogram(loss*q.value,bins=64); sig=np.sqrt(w@C@w*q.horizon); pv,pe=par(sig,q.confidence,'normal');tv,te=par(sig,q.confidence,'student_t'); return {'var':v*q.value,'es':e*q.value,'n':len(loss),'tail_mass':len(loss)*(1-q.confidence),'hist':[{'lo':float(edges[i]),'hi':float(edges[i+1]),'count':int(n)} for i,n in enumerate(counts)],'fan':fan,'normal':[pv*q.value,pe*q.value],'student_t':[tv*q.value,te*q.value],'annual_vol':float(np.sqrt(w@C@w*252)),'weights':records(pd.DataFrame({'asset':ids,'sector':sectors,'weight':w,'exposure':w*q.value}))}
@app.post('/api/simulate')
def run(q:Request):return simulate(q)
@app.get('/api/strategies')
def strategies():return W.index.tolist()
allowed=['expected_stress_results','expected_reverse_stress_results','expected_risk_contributions','expected_risk_limit_results','expected_liquidity_risk','expected_risk_mitigation','expected_drawdown_metrics','expected_portfolio_pnl','backtest_summary','backtest_daily','monte_carlo_results','expected_conditional_risk','correlation_matrix','stress_scenario_assumptions']
@app.get('/api/reference/{name}')
def reference(name:str,strategy:str='Global minimum variance'):
 if name not in allowed:raise HTTPException(404,'Unknown dataset')
 d=read(name)
 if 'strategy' in d:d=d[d.strategy==strategy]
 return records(d)
@app.get('/api/download/{name}')
def download(name:str):
 if name not in allowed:raise HTTPException(404)
 return FileResponse(D/(name+'.csv'),filename=name+'.csv')
@app.get('/api/validation')
def validation():return records(pd.read_csv(P/'validation.csv'))
app.mount('/',StaticFiles(directory=P/'static',html=True),name='static')
