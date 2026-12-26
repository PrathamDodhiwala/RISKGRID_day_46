from pathlib import Path
import numpy as np, pandas as pd, shutil
from scipy.stats import norm,t,chi2
from scipy.special import xlogy
from scipy.optimize import linprog
from sklearn.covariance import LedoitWolf
P=Path(__file__).resolve().parent; S=P.parent/'Day_45_VOLATIS'; Q=P.parent/'Day_44_QUANTUM'
def save(n,rows,cols=None):
 d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=cols); d.to_csv(P/(n+'.csv'),index=False); return d
for n in ['investment_universe','historical_market_data','asset_returns','benchmark_returns','portfolio_weights']:
 if (S/(n+'.csv')).exists(): shutil.copyfile(S/(n+'.csv'),P/(n+'.csv'))
u=pd.read_csv(P/'investment_universe.csv').set_index('asset_id'); a=pd.read_csv(P/'asset_returns.csv'); R=a.pivot(index='trading_date',columns='asset_id',values='daily_return').dropna(); ids=R.columns; X=R.values; sectors=u.loc[ids,'sector'].values; V=1e6; W=pd.read_csv(P/'portfolio_weights.csv').pivot(index='strategy',columns='asset_id',values='weight').loc[['Equal weight','Global minimum variance','Maximum Sharpe','Risk parity'],ids]; C=LedoitWolf().fit(X).covariance_; H=np.cov(X,rowvar=False); corr=np.corrcoef(X,rowvar=False); train=X[R.index<'2025-01-01']; trcorr=np.corrcoef(train,rowvar=False); mu=X.mean(0); nu=6; cs=[.90,.95,.975,.99]; hs=[1,5,10,20]; wins=[60,125,252,500]; rng=np.random.default_rng(46026)
assert len(R)==899 and len(ids)==35 and np.allclose(W.sum(1),1) and np.linalg.eigvalsh(C).min()>0
for name,m in [('covariance_matrix',C),('correlation_matrix',corr)]: save(name,pd.DataFrame(m,index=ids,columns=ids).rename_axis('asset_id').reset_index())
def tail(l,c):
 l=np.sort(l)[::-1]; k=len(l)*(1-c); j=int(np.floor(k)); return (l[:j].sum()+(k-j)*l[j])/k
def risk(l,c): return np.quantile(l,c),tail(l,c)
def par(m,s,c,dist='normal'):
 if dist=='normal': z=norm.ppf(c); e=norm.pdf(z)/(1-c)
 else: z0=t.ppf(c,nu); f=np.sqrt((nu-2)/nu); z=z0*f; e=f*(nu+z0*z0)/(nu-1)*t.pdf(z0,nu)/(1-c)
 return -m+s*z,-m+s*e
ex=[]; pnl=[]; hist=[]; param=[]; es=[]; attr=[]; dd=[]; cond=[]; limits=[]; stress=[]; detail=[]; rev=[]; liq=[]; mit=[]; bt=[]; bts=[]; mc=[]; mcp=[]; simdraw=[]; simdist=[]
ew=pd.read_csv(S/'expected_ewma_volatility.csv'); ew=ew[(ew.decay==.94)&ew.asset_id.isin(ids)]; shutil.copyfile(S/'expected_ewma_volatility.csv',P/'conditional_volatility.csv'); E=ew.pivot(index='trading_date',columns='asset_id',values='forecast_variance').reindex(index=R.index,columns=ids).values
sc=[('Base',0,None,0,1,0,1),('Broad equity decline',-.15,None,0,1.5,0,1),('Technology crash',0,'IT',-.35,1.5,.1,1),('Manufacturing recession',0,'Manufacturing',-.25,1.3,.1,1),('Banking deterioration',0,'Banking',-.30,1.4,.1,1),('Inflation shock',-.08,None,0,1.3,.1,1),('Rates increase',-.07,None,0,1.2,.1,1),('Rates decline',.05,None,0,1,0,1),('Volatility doubling',0,None,0,2,0,1),('Correlation convergence',0,None,0,1,.6,1),('Liquidity deterioration',0,None,0,1,0,3),('Combined severe',-.25,'IT',-.15,2,.6,3)]
save('stress_scenario_assumptions',sc,['scenario','market_return','sector','sector_increment','vol_multiplier','correlation_blend','spread_multiplier'])
adv=pd.read_csv(P/'historical_market_data.csv').groupby('asset_id').volume.mean().reindex(ids).values; price=u.loc[ids,'adjusted_price'].values
for name,row in W.iterrows():
 w=row.values; r=X@w; wealth=V*np.cumprod(1+r); opening=np.r_[V,wealth[:-1]]; peak=np.maximum.accumulate(np.r_[V,wealth])[1:]; draw=wealth/peak-1; duration=0; longest=0
 for i,date in enumerate(R.index):
  duration=duration+1 if draw[i]<-1e-12 else 0; longest=max(longest,duration); pnl.append([name,date,opening[i],r[i],opening[i]*r[i],wealth[i],peak[i],draw[i],duration])
 dd.append([name,draw.min(),draw[-1],longest,duration,wealth[-1],np.mean(draw<0)])
 for j,id in enumerate(ids):
  ex.append([name,id,sectors[j],w[j],V*w[j]]); qty=V*w[j]/price[j]; liq.append([name,id,qty,adv[j],.05,.002,np.ceil(qty/(.05*adv[j])),V*w[j]*.001])
 for window in wins:
  for h in hs:
   l=-(np.lib.stride_tricks.sliding_window_view(1+r[-window:],h).prod(1)-1)
   for c in cs:
    v,e=risk(l,c); hist.append([name,window,h,c,len(l),len(l)*(1-c),v,e,v*V,e*V]);
 for covname,cov in [('sample',H),('shrinkage',C),('conditional',np.diag(np.sqrt(E[-1]))@trcorr@np.diag(np.sqrt(E[-1])))]:
  for meanname,m in [('zero',0),('historical',mu@w)]:
   for h in hs:
    for c in cs:
     for dist in ['normal','student_t']:
      v,e=par(m*h,np.sqrt(w@cov@w*h),c,dist); param.append([name,covname,meanname,h,c,dist,v,e,v*V,e*V])
 s=np.sqrt(w@C@w); marginal=C@w/s; z=norm.ppf(.975); l=-r; order=np.argsort(l)[::-1]; k=len(l)*.025; tw=np.zeros(len(l)); j=int(k); tw[order[:j]]=1; tw[order[j]]=k-j; escomp=-(tw@X)*w/k
 for i,id in enumerate(ids): attr.append([name,id,sectors[i],w[i],marginal[i]*np.sqrt(252),w[i]*marginal[i]*np.sqrt(252),z*marginal[i]*V,z*w[i]*marginal[i]*V,escomp[i]*V, (z*s-z*np.sqrt(np.delete(w,i)@np.delete(np.delete(C,i,0),i,1)@np.delete(w,i)))*V])
 assert np.isclose(escomp.sum(),tail(l,.975))
 for i in range(len(R)):
  if np.isfinite(E[i]).all():
   cov=np.diag(np.sqrt(E[i]))@trcorr@np.diag(np.sqrt(E[i])); sig=np.sqrt(w@cov@w); v,e=par(0,sig,.975); cond.append([name,R.index[i],sig*np.sqrt(252),v*V,e*V])
 for scen,mkt,sec,extra,mult,blend,spread in sc:
  shock=np.full(len(w),mkt)+extra*(sectors==sec); pos=V*w*(1+shock); val=pos.sum(); drift=pos/val; st=mult**2*((1-blend)*C+blend*np.outer(np.sqrt(np.diag(C)),np.sqrt(np.diag(C)))); sig=np.sqrt(drift@st@drift); v,e=par(0,sig,.975); cost=val*.001*spread; stress.append([name,scen,V-val,val,sig*np.sqrt(252),v*val,e*val,v/.015,e/.025,cost]);
  for i,id in enumerate(ids): detail.append([name,scen,id,sectors[i],-V*w[i]*shock[i],pos[i],drift[i]])
 sectormax=max(w[sectors==x].sum() for x in set(sectors)); v,e=par(0,s,.975)
 for metric,value,cap in [('VaR97.5',v,.015),('ES97.5',e,.025),('annual_vol',s*np.sqrt(252),.12),('single_asset',max(w),.12),('sector',sectormax,.25),('max_drawdown',-draw.min(),.20)]: limits.append([name,metric,value,cap,value/cap,max(0,cap-value),max(0,value-cap),value>cap+1e-10])
 rev.extend([[name,'market decline',.2,'strict above boundary'],[name,'largest sector decline',.2/sectormax,'no breach within 100% if boundary >=1' if .2/sectormax>=1 else 'strict above boundary'],[name,'volatility multiplier',.12/(s*np.sqrt(252)),'strict above boundary']])
 for method,ww in [('original',w),('25% cash',.75*w),('blend equal',.5*w+.5/len(w))]:
  vv,ee=par(0,np.sqrt(ww@C@ww),.975); turn=(np.abs(ww-w).sum()+abs(1-ww.sum()))/2; mit.append([name,method,vv*V,ee*V,(v-vv)*V,(e-ee)*V,turn,np.abs(ww-w).sum()*V*.001,ww@mu*252,max(ww)])
 # causal daily forecasts, fixed inherited weights: diagnostic only, not strategy backtest
 for i in range(252,len(r)):
  date=R.index[i]; split='validation' if '2025'<=date<'2026' else 'test' if date>='2026' else 'estimation'; past=r[i-252:i]; sd=past.std(ddof=1)
  for c in [.95,.975,.99]:
   candidates={'historical':np.quantile(-past,c),'normal':par(0,sd,c)[0],'student_t':par(0,sd,c,'student_t')[0]}
   if np.isfinite(E[i]).all(): candidates['EWMA']=par(0,np.sqrt(w@(np.diag(np.sqrt(E[i]))@trcorr@np.diag(np.sqrt(E[i])))@w),c)[0]
   for model,q in candidates.items(): bt.append([name,date,split,model,c,q,-r[i],-r[i]>q,(c-(-r[i]<q))*(-r[i]-q)])
 # simulate 50k 20-session paths using exact joint draws, batched
 for method in ['normal','student_t','joint_bootstrap','block_bootstrap','conditional_normal']:
  paths=[]; md=[]; cov=C if method!='conditional_normal' else np.diag(np.sqrt(E[-1]))@trcorr@np.diag(np.sqrt(E[-1])); L=np.linalg.cholesky(cov); rejected=0
  for batch in range(10):
   n=5000
   if method=='joint_bootstrap': z=X[rng.integers(len(X),size=(n,20))]
   elif method=='block_bootstrap': z=X[(rng.integers(len(X)-4,size=(n,4,1))+np.arange(5)).reshape(n,20)]
   else:
    z=rng.standard_normal((n,20,35))@L.T
    if method=='student_t': z*=np.sqrt((nu-2)/rng.chisquare(nu,size=(n,20,1)))
    # reject entire path and redraw only if necessary; no clipping
    bad=(z<=-1).any(axis=(1,2))
    while bad.any():
     rejected+=bad.sum(); zz=rng.standard_normal((bad.sum(),20,35))@L.T
     if method=='student_t': zz*=np.sqrt((nu-2)/rng.chisquare(nu,size=(bad.sum(),20,1)))
     z[bad]=zz; bad=(z<=-1).any(axis=(1,2))
   wp=np.cumprod(1+z@w,axis=1); wp=np.column_stack([np.ones(n),wp]); paths.append(wp); md.extend((wp/np.maximum.accumulate(wp,axis=1)-1).min(1))
  paths=np.concatenate(paths); loss=1-paths[:,-1];
  for c in cs:
   vv,ee=risk(loss,c); mc.append([name,method,20,c,len(loss),vv*V,ee*V,rejected])
  for day in range(21): mcp.append([name,method,day,*np.quantile(paths[:,day]*V,[.05,.5,.95])])
  simdraw.append([name,method,np.quantile(md,.05),np.median(md),np.min(md)])
  counts,edges=np.histogram(loss*V,bins=60); simdist.extend([[name,method,edges[i],edges[i+1],counts[i]] for i in range(60)])
for n,rows,cols in [
('portfolio_exposures',ex,'strategy asset_id sector weight exposure_inr'),('expected_portfolio_pnl',pnl,'strategy date opening_inr return pnl_inr closing_inr peak_inr drawdown duration'),('expected_historical_var',hist,'strategy window horizon confidence observations tail_mass var es var_inr es_inr'),('expected_parametric_var',param,'strategy covariance mean horizon confidence distribution var es var_inr es_inr'),('expected_risk_contributions',attr,'strategy asset_id sector weight marginal_annual_vol component_annual_vol marginal_var_inr component_var_inr historical_es_component_inr incremental_var_inr'),('expected_drawdown_metrics',dd,'strategy max_drawdown current_drawdown longest_duration current_duration final_wealth time_underwater_fraction'),('expected_conditional_risk',cond,'strategy date annual_vol var975_inr es975_inr'),('expected_risk_limit_results',limits,'strategy metric value limit utilisation remaining excess breach'),('expected_stress_results',stress,'strategy scenario loss_inr remaining_inr annual_vol var975_inr es975_inr var_util es_util liquidation_cost_inr'),('stress_asset_detail',detail,'strategy scenario asset_id sector loss_inr remaining_inr drift_weight'),('expected_reverse_stress_results',rev,'strategy shock boundary status'),('expected_liquidity_risk',liq,'strategy asset_id shares adv_shares participation spread liquidation_days estimated_cost_inr'),('expected_risk_mitigation',mit,'strategy modification var_inr es_inr var_reduction_inr es_reduction_inr one_way_turnover cost_inr historical_annual_mean max_weight'),('backtest_daily',bt,'strategy date split model confidence var loss exception quantile_loss'),('monte_carlo_results',mc,'strategy method horizon confidence paths var_inr es_inr rejected_paths'),('simulation_fan',mcp,'strategy method day p05 median p95'),('simulation_drawdown',simdraw,'strategy method p05_drawdown median_drawdown worst_drawdown'),('simulation_histogram',simdist,'strategy method lower_inr upper_inr count')]: save(n,rows,cols.split())
b=pd.DataFrame(bt,columns='strategy date split model confidence var loss exception quantile_loss'.split());
for keys,g in b.groupby(['strategy','split','model','confidence']):
 x=g.exception.astype(int).values; n=len(x); k=x.sum(); p=1-keys[-1]; ph=k/n; ll=lambda k,n,p:xlogy(k,p)+xlogy(n-k,1-p); uc=2*(ll(k,n,ph)-ll(k,n,p)); n00=((x[:-1]==0)&(x[1:]==0)).sum(); n01=((x[:-1]==0)&(x[1:]==1)).sum(); n10=((x[:-1]==1)&(x[1:]==0)).sum(); n11=((x[:-1]==1)&(x[1:]==1)).sum(); ind=np.nan
 if n00+n01 and n10+n11:
  ind=2*(ll(n01,n00+n01,n01/(n00+n01))+ll(n11,n10+n11,n11/(n10+n11))-ll(n01+n11,n-1,(n01+n11)/(n-1)))
 bts.append([*keys,n,k,n*p,uc,chi2.sf(uc,1),ind,chi2.sf(ind,1),chi2.sf(uc+ind,2),g.quantile_loss.mean()])
save('backtest_summary',bts,'strategy split model confidence n exceptions expected kupiec_lr kupiec_p independence_lr independence_p conditional_coverage_p quantile_loss'.split())
save('expected_expected_shortfall',pd.concat([pd.read_csv(P/'expected_historical_var.csv').assign(method='historical'),pd.read_csv(P/'expected_parametric_var.csv').assign(method='parametric')],ignore_index=True))
print(pd.read_csv(P/'expected_stress_results.csv').query("scenario=='Combined severe'")); print(pd.read_csv(P/'monte_carlo_results.csv').query("confidence==0.975"))
