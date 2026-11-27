from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent / "dataset" / "Blade_temperature_dataset_20260916"
OUT = Path(__file__).parent / "results"


def bilinear(image, uv):
    u = np.clip(uv[:, 0], 0, image.shape[1] - 1.001)
    v = np.clip(uv[:, 1], 0, image.shape[0] - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = u - u0, v - v0
    return ((1-du)*(1-dv)*image[v0, u0] + du*(1-dv)*image[v0, u0+1]
            + (1-du)*dv*image[v0+1, u0] + du*dv*image[v0+1, u0+1])


def kernel(a, b, length):
    return np.exp(-0.5 * ((a[:, None, :] - b[None, :, :]) ** 2).sum(2) / length**2)


def rbf_predict(x, y, q, length, noise=0.08):
    return kernel(q, x, length) @ np.linalg.solve(kernel(x, x, length) + noise*np.eye(len(x)), y)


def fit_predict(train_x, cfd_train, mslf_train, truth_train, query_x, cfd_query, mslf_query, length, lam=3.0):
    # Calibrate the image-to-CFD discrepancy with a shrinkage coefficient, then
    # interpolate only the remaining local residual. Shrinkage protects against
    # unstable image values and imperfect 2D/3D registration.
    d = mslf_train - cfd_train
    target = truth_train - cfd_train
    a = float(np.dot(d, target) / (np.dot(d, d) + lam * len(d)))
    a = float(np.clip(a, 0.0, 1.0))
    local = target - a*d
    return cfd_query + a*(mslf_query-cfd_query) + rbf_predict(train_x, local, query_x, length), a


def main():
    OUT.mkdir(exist_ok=True)
    conditions = pd.read_csv(ROOT / "conditions.csv")
    tc_all = pd.read_csv(ROOT / "TC/temperatures.csv")
    landmarks = pd.read_csv(ROOT / "MSLF/landmarks.csv")
    design = np.c_[landmarks[["x_m", "y_m", "z_m"]], np.ones(len(landmarks))]
    camera = np.linalg.lstsq(design, landmarks[["u_px", "v_px"]], rcond=None)[0]
    landmark_pred = design @ camera
    landmark_rmse = np.sqrt(np.mean((landmark_pred-landmarks[["u_px", "v_px"]].to_numpy())**2, axis=0))
    rows=[]
    for _, cond in conditions.iterrows():
        case=cond.case_name
        cfd=pd.read_csv(ROOT/cond.cfd_surface_csv)
        image=np.loadtxt(ROOT/cond.mslf_file,delimiter=',')+273.15
        xyz=cfd[["x_m","y_m","z_m"]].to_numpy()
        uv=np.c_[xyz,np.ones(len(xyz))]@camera
        inside=(uv[:,0]>=0)&(uv[:,0]<439)&(uv[:,1]>=0)&(uv[:,1]<687)
        mslf=np.full(len(cfd),np.nan)
        mslf[inside]=bilinear(image,uv[inside])
        tc=tc_all[tc_all.case_name==case].merge(cfd[["global_node_id_1based","temperature_K"]].rename(columns={"temperature_K":"cfd_K"}),left_on="cfd_node_id_1based",right_on="global_node_id_1based")
        idx=tc.cfd_node_id_1based.to_numpy(dtype=int)-1
        center=xyz.mean(0); scale=xyz.std(0)
        x=(xyz-center)/scale; xt=x[idx]
        mt=mslf[idx]; ct=tc.cfd_K.to_numpy(); truth=tc.temperature_K.to_numpy()
        lengths=[.25,.35,.5,.7,1.0]
        best=None
        for length in lengths:
            pred=[]; weights=[]
            for i in range(len(tc)):
                keep=np.arange(len(tc))!=i
                p,a=fit_predict(xt[keep],ct[keep],mt[keep],truth[keep],xt[i:i+1],ct[i:i+1],mt[i:i+1],length)
                pred.append(p[0]); weights.append(a)
            rmse=float(np.sqrt(np.mean((np.asarray(pred)-truth)**2)))
            if best is None or rmse<best[0]: best=(rmse,length,np.asarray(pred),np.mean(weights))
        rmse,length,loo,mean_a=best
        # Outside the calibrated image footprint, revert to CFD before spatial correction.
        mslf_safe=np.where(np.isfinite(mslf),mslf,cfd.temperature_K.to_numpy())
        fused,a=fit_predict(xt,ct,mt,truth,x,cfd.temperature_K.to_numpy(),mslf_safe,length)
        output=cfd[["global_node_id_1based","surface","x_m","y_m","z_m"]].copy()
        output["u_px"]=uv[:,0]; output["v_px"]=uv[:,1]
        output["cfd_temperature_K"]=cfd.temperature_K
        output["mslf_projected_temperature_K"]=mslf
        output["fused_temperature_K"]=fused
        output.to_csv(OUT/f"{case}_multisource_assimilated.csv",index=False)
        rows.append(dict(case_name=case,flow_g_s=cond.recorded_coolant_mass_flow_g_s,image_weight=a,length_scale=length,
            raw_mae_K=np.mean(abs(ct-truth)),raw_rmse_K=np.sqrt(np.mean((ct-truth)**2)),
            fused_loo_mae_K=np.mean(abs(loo-truth)),fused_loo_rmse_K=rmse,
            fused_min_C=fused.min()-273.15,fused_mean_C=fused.mean()-273.15,fused_max_C=fused.max()-273.15,
            image_coverage_pct=inside.mean()*100))
    result=pd.DataFrame(rows).sort_values("flow_g_s")
    result.to_csv(OUT/"multisource_cross_validation_metrics.csv",index=False)
    print("Landmark affine RMSE [u,v] px:",landmark_rmse.round(3))
    print(result.round(3).to_string(index=False))


if __name__=="__main__": main()
