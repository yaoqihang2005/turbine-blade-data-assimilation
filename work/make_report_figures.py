from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

W=Path(__file__).parent; R=W/'results'; D=W/'dataset'/'Blade_temperature_dataset_20260916'; F=W/'report_figures'; F.mkdir(exist_ok=True)

def main():
    m=pd.read_csv(R/'multisource_cross_validation_metrics.csv')
    t=pd.read_csv(R/'cross_validation_metrics.csv').rename(columns={'loo_fused_mae_K':'tc_mae','loo_fused_rmse_K':'tc_rmse'})
    q=m.merge(t[['case_name','tc_mae','tc_rmse']],on='case_name').sort_values('flow_g_s')
    plt.figure(figsize=(7.2,4.2)); x=np.arange(len(q)); w=.25
    plt.bar(x-w,q.raw_mae_K,w,label='Raw CFD'); plt.bar(x,q.tc_mae,w,label='CFD + TC'); plt.bar(x+w,q.fused_loo_mae_K,w,label='Adaptive multisource')
    plt.xticks(x,[f'{v:g}' for v in q.flow_g_s]); plt.xlabel('Recorded coolant mass flow (g/s)'); plt.ylabel('Leave-one-out MAE (K)'); plt.grid(axis='y',alpha=.25); plt.legend(); plt.tight_layout(); plt.savefig(F/'cv_comparison.png',dpi=220); plt.close()
    plt.figure(figsize=(7.2,4.2)); plt.plot(q.flow_g_s,q.fused_mean_C,'o-',label='Mean'); plt.fill_between(q.flow_g_s,q.fused_min_C,q.fused_max_C,alpha=.22,label='Surface range'); plt.xlabel('Recorded coolant mass flow (g/s)'); plt.ylabel('Assimilated temperature (deg C)'); plt.grid(alpha=.25); plt.legend(); plt.tight_layout(); plt.savefig(F/'flow_temperature.png',dpi=220); plt.close()
    case='case3_14g_FR'; a=pd.read_csv(R/f'{case}_multisource_assimilated.csv'); fig,ax=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    for j,(col,title) in enumerate([('cfd_temperature_K','Raw CFD'),('fused_temperature_K','Assimilated field')]):
        s=ax[j].scatter(a.x_m*1000,a.z_m*1000,c=a[col]-273.15,s=1,cmap='inferno',vmin=330,vmax=500); ax[j].set_title(title); ax[j].set_xlabel('x (mm)'); ax[j].set_ylabel('z (mm)'); fig.colorbar(s,ax=ax[j],label='Temperature (deg C)')
    fig.savefig(F/'case3_fields.png',dpi=240); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.8)); ax.axis('off'); boxes=[(.04,.38,.18,.28,'Sensors\nflow, pressure, TC'),(.30,.38,.18,.28,'Remote DAQ\nCJC, isolation, Ethernet'),(.56,.58,.18,.25,'CFD prior\ncomplete field'),(.56,.18,.18,.25,'MSLF image\nwide-area observation'),(.80,.38,.17,.28,'Assimilation\nvalidated temperature field')]
    for x0,y0,ww,hh,txt in boxes: ax.add_patch(plt.Rectangle((x0,y0),ww,hh,fill=False,lw=1.5)); ax.text(x0+ww/2,y0+hh/2,txt,ha='center',va='center')
    for a0,b0 in [((.22,.52),(.30,.52)),((.48,.52),(.56,.70)),((.48,.52),(.56,.30)),((.74,.70),(.80,.56)),((.74,.30),(.80,.44))]: ax.annotate('',xy=b0,xytext=a0,arrowprops=dict(arrowstyle='->',lw=1.5))
    ax.set_xlim(0,1); ax.set_ylim(0,1); fig.savefig(F/'system_architecture.png',dpi=220,bbox_inches='tight'); plt.close(fig)
if __name__=='__main__': main()
