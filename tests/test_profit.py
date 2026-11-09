import numpy as np
from src.profit import campaign_profit
def test_profit():
 r=campaign_profit(np.array([.9,.1,.5,.2]),np.array([100]*4),k=.25,save_rate=.5,cost=5)
 assert r['gross_saved']==45 and r['net_profit']==40
