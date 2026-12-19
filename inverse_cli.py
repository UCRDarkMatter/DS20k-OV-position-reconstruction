#!/usr/bin/env python3
import argparse, json, math, csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from models import MLPInverse, MLPInverse_simple, MLPInverse_Cartesian,MLPInverse_funnel,MLPInverse_Reduced

### Prediction for MLPInverse
def PredictInverse(inputs,ckpt_name="inverse_mlp.pt",meta_name="inverse_meta.json"):
    with open(meta_name) as f: meta = json.load(f)
    model = MLPInverse(in_dim=meta["inputs"], out_dim=4, hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(ckpt_name, map_location="cpu"))
    model.eval()

    s = float(inputs[:128].sum())
    if s <= 0:
        print("Zero total p.e. in selected sample.")
        return -666,-666,-666,-666
    occ_norm = (inputs[:128] / s).astype(np.float32)
    occ_norm = 50*occ_norm-1
    times_norm = inputs[128:]/5
    inputs=np.concatenate((occ_norm,times_norm))

    # Channel Occupancies -> coords
    x = torch.from_numpy(inputs).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)
        pred = torch.stack((pred[0],pred[1],pred[2],pred[3]),dim=1)
        rho_hat, cosphi_hat, sinphi_hat, z_hat = pred.squeeze(0).cpu().numpy().tolist()
    return rho_hat, cosphi_hat, sinphi_hat, z_hat

### Prediction for MLPInverse_Reduced
def PredictInverseReduced(inputs,ckpt_name="inverse_mlp_reduced.pt",meta_name="inverse_meta_reduced.json"):
    with open(meta_name) as f: meta = json.load(f)
    model = MLPInverse_Reduced(in_dim=meta["inputs"], hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(ckpt_name, map_location="cpu"))
    model.eval()

    s = float(inputs[:128].sum())
    if s <= 0:
        print("Zero total p.e. in selected sample.")
        return -666,-666,-666,-666
    occ_norm = (inputs[:128] / s).astype(np.float32)
    occ_norm = 50*occ_norm-1
    times_norm = inputs[128:]/5
    inputs=np.concatenate((occ_norm,times_norm))

    # Channel Occupancies -> coords
    x = torch.from_numpy(inputs).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)
        pred = torch.stack((pred[0],pred[1]),dim=1)
        rho_hat, z_hat = pred.squeeze(0).cpu().numpy().tolist()
    return rho_hat, z_hat

def PredictInverseNoTime(chs,ckpt_name="inverse_mlp.pt",meta_name="inverse_meta.json"):
    with open(meta_name) as f: meta = json.load(f)
    model = MLPInverse(in_dim=meta["inputs"], out_dim=4, hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(ckpt_name, map_location="cpu"))
    model.eval()

    s = float(chs.sum())
    if s <= 0:
        st.error("Zero total p.e. in selected sample."); st.stop()
    occ_norm = (chs / s).astype(np.float32)
    occ_norm = 50*occ_norm-1

    # Channel Occupancies -> coords
    x = torch.from_numpy(occ_norm).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)
        pred = torch.stack((pred[0],pred[1],pred[2],pred[3]),dim=1)
        rho_hat, cosphi_hat, sinphi_hat, z_hat = pred.squeeze(0).cpu().numpy().tolist()
    return rho_hat, cosphi_hat, sinphi_hat, z_hat

def PredictInverseFunnel(chs,ckpt_name="inverse_mlp.pt",meta_name="inverse_meta.json"):
    with open(meta_name) as f: meta = json.load(f)
    model = MLPInverse_funnel(in_dim=meta["inputs"], out_dim=4, hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(ckpt_name, map_location="cpu"))
    model.eval()

    s = float(chs.sum())
    if s <= 0:
        st.error("Zero total p.e. in selected sample."); st.stop()
    occ_norm = (chs / s).astype(np.float32)
    occ_norm = 50*occ_norm-1

    # Channel Occupancies -> coords
    x = torch.from_numpy(occ_norm).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)
        pred = torch.stack((pred[0],pred[1],pred[2],pred[3]),dim=1)
        rho_hat, cosphi_hat, sinphi_hat, z_hat = pred.squeeze(0).cpu().numpy().tolist()
    return rho_hat, cosphi_hat, sinphi_hat, z_hat

def PredictInverseSimple(chs,ckpt_name="inverse_mlp_s.pt",meta_name="inverse_meta_s.json"):
    with open(meta_name) as f: meta = json.load(f)
    model = MLPInverse_simple(in_dim=meta["nChannels"], out_dim=4, hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(ckpt_name, map_location="cpu"))
    model.eval()

    s = float(chs.sum())
    if s <= 0:
        st.error("Zero total p.e. in selected sample."); st.stop()
    occ_norm = (chs / s).astype(np.float32)

    # Channel Occupancies -> coords
    x = torch.from_numpy(occ_norm).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)
        rho_hat, cosphi_hat, sinphi_hat, z_hat = pred.squeeze(0).cpu().numpy().tolist()
    return rho_hat, cosphi_hat, sinphi_hat, z_hat

def PredictInverseCartesian(chs,ckpt_name="inverse_mlp_cart.pt",meta_name="inverse_meta_cart.json"):
    with open(meta_name) as f: meta = json.load(f)
    model = MLPInverse_Cartesian(in_dim=meta["nChannels"], out_dim=3, hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(ckpt_name, map_location="cpu"))
    model.eval()

    s = float(chs.sum())
    if s <= 0:
        st.error("Zero total p.e. in selected sample."); st.stop()
    occ_norm = (chs / s).astype(np.float32)

    # Channel Occupancies -> coords
    x = torch.from_numpy(occ_norm).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)
        pred = torch.stack((pred[0],pred[1],pred[2]),dim=1)
        x_hat, y_hat, z_hat = pred.squeeze(0).cpu().numpy().tolist()
    return x_hat, y_hat, z_hat

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="inverse_mlp.pt")
    p.add_argument("--meta", default="inverse_meta.json")
    p.add_argument("--chs",  required=True,help="provide a channel distribution!")
    args = p.parse_args()

    with open(args.meta) as f: meta = json.load(f)
    model = MLPInverse(in_dim=meta["nChannels"], out_dim=4, hidden=meta["hidden"], depth=meta["depth"]).float()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    
    chs = np.loadtxt(args.chs,float)

    s = float(chs.sum())
    if s <= 0:
        st.error("Zero total p.e. in selected sample."); st.stop()
    occ_norm = (chs / s).astype(np.float32)

    # Channel Occupancies -> coords
    x = torch.from_numpy(occ_norm).unsqueeze(0).float()
    with torch.no_grad():
        print(model(x))
        rho_hat, cosphi_hat, sinphi_hat, z_hat = model(x).squeeze(0).cpu().numpy().tolist()
 

    print(f"Reconstructed coordinates: ρ̂ = {rho_hat:.3f} m,  cosφ̂ = {cosphi_hat:.3f}°, sinφ = {sinphi_hat} ẑ = {z_hat:.3f} m")
