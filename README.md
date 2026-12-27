# RISKGRID / Day 46

[![Watch the demo](media/poster.jpg)](media/demo.mp4)

▶ **[Watch the demo video](media/demo.mp4)**

Portfolio Risk Cartography Studio. Synthetic financial research only.

## Windows setup
Open this folder in VS Code PowerShell:
```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```
Open http://localhost:8000. Run `python validate.py` from backend to regenerate validation.csv.

Live historical loss distribution, Gaussian and Student t Monte Carlo (scalar portfolio returns), joint-date bootstrap and five-day moving block bootstrap. 50,000 simulation paths, fixed seed, constant weights, 6 degrees of freedom for Student t. The window affects only historical simulations; normal/t use supplied shrinkage covariance and bootstrap uses all 899 returns. The analytical comparison uses additive square-root horizon scaling, unlike compounded simulated paths. Historical ES uses fractional tail mass. Histogram bins crossing VaR are highlighted; exact VaR and ES markers are separate. Reference workspaces use the original INR 1 million notional and do not respond to the live notional/horizon/confidence controls. Source data and all 30 delivered files are preserved under reference. Source build_reference.py depends on prior project folders; it is not needed to run this app. No live feeds, trading or investment advice. Full-sample inherited weights limit interpretation of forecast diagnostics. No EVT/copula fitting or independent reproduction of collaborator Monte Carlo paths. No production authentication.
