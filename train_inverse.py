#!/usr/bin/env python3
import argparse, json
import numpy as np
import torch
import time as tm
from torch.utils.data import DataLoader, TensorDataset
from models import MLPInverse, MLPInverse_simple, MLPInverse_Cartesian, MLPInverse_Reduced

def tic():
    # Initialize clock for timing
    global startTime_for_tictoc
    startTime_for_tictoc = tm.perf_counter_ns()
    return

def toc():
    # report time since last tic() initialization in seconds
    if 'startTime_for_tictoc' in globals():
        global most_recent_toc
        if most_recent_toc > startTime_for_tictoc: print("Toc Warning: Tic not reset.",end="  ")
        most_recent_toc = tm.perf_counter_ns()
        print (f"Elapsed time is {(tm.perf_counter_ns() - startTime_for_tictoc)*1e-9:.3f} seconds.")
    else:
        print ("Toc Error: start time not set")
    return
global most_recent_toc
most_recent_toc = -666

# ---------- dataset loader handles Channel Occupancies, Channel Times --> rho, cos(phi), sin(phi), z ----------
def load_dataset(npz_file, min_sum=0.0):
    d = np.load(npz_file, allow_pickle=False)
    occs = d['occs'] # normalized occupancy per channel
    times = d['times'] # assumes time is in units of samples (128 ns)
    rhos = d['pos_rho']
    cosphis = d['pos_cphi']
    sinphis = d['pos_sphi']
    zs = d['pos_z']

    nChannels = 128*2 # one occupancy, one time per channel
    out_dim = 4

    # vectorize inputs (X) and truths (Y)
    X, Y = np.array([[-666]*nChannels]*len(rhos), dtype=np.float32), np.array([[-666]*out_dim]*len(rhos), dtype=np.float32)

    total_events = 0
    for ev in range(len(rhos)):
        if occs[ev].sum() <= min_sum: continue
        total_events +=1
        # separately normalize occs and times into approximately -1 to 1 range
        ev_occs = 50*occs[ev]-1
        ev_times = times[ev]/5
        X[ev] = np.concatenate((ev_occs,ev_times))
        Y[ev] = ([rhos[ev],cosphis[ev],sinphis[ev],zs[ev]])
        

    X = X[:total_events]
    Y = Y[:total_events]
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if len(X) == 0:
        print("[load_dataset] WARNING: zero usable samples.")
        return np.zeros((0, nChannels), np.float32), np.zeros((0, 4), np.float32), nChannels

    print(f"[load_dataset] nChannels={nChannels}, samples={len(X)}")
    return X, Y, nChannels

def load_dataset_reduced(npz_file, min_sum=0.0):
    d = np.load(npz_file, allow_pickle=False)
    occs = d['occs']
    times = d['times'] # assumes time is in units of samples (128 ns)
    rhos = d['pos_rho']
    cosphis = d['pos_cphi']
    sinphis = d['pos_sphi']
    zs = d['pos_z']

    nChannels = 128*2
    out_dim = 2

    X, Y = np.array([[-666]*nChannels]*len(rhos), dtype=np.float32), np.array([[-666]*out_dim]*len(rhos), dtype=np.float32)

    # vectorize inputs (X) and truths (Y)
    total_events = 0
    for ev in range(len(rhos)):
        if occs[ev].sum() <= min_sum: continue
        total_events +=1
        ev_occs = 50*occs[ev]-1
        ev_times = times[ev]/5
        X[ev] = np.concatenate((ev_occs,ev_times))
        Y[ev] = ([rhos[ev],zs[ev]])

    X = X[:total_events]
    Y = Y[:total_events]
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if len(X) == 0:
        print("[load_dataset] WARNING: zero usable samples.")
        return np.zeros((0, nChannels), np.float32), np.zeros((0, 2), np.float32), nChannels
    print(f"[load_dataset] nChannels={nChannels}, samples={len(X)}")
    return X, Y, nChannels

def load_dataset_cart(npz_file, min_sum=0.0):
    d = np.load(npz_file, allow_pickle=False)
    occs = d['occs']
    times = d['times']
    xs = d['pos_x']
    ys = d['pos_y']
    zs = d['pos_z']

    nChannels = 128*2
    out_dim = 3

    X, Y = np.array([[-666]*nChannels]*len(xs), dtype=np.float32), np.array([[-666]*out_dim]*len(xs), dtype=np.float32)

    total_events = 0
    for ev in range(len(xs)):
        if occs[ev].sum() <= min_sum: continue
        total_events +=1
        occs = 50*occs[ev]-1
        times = times[ev]/50

        X[ev] = np.concatenate((occs,times))
        #X[ev] = occs[ev]
        Y[ev] = ([xs[ev],ys[ev],zs[ev]])

    X = X[:total_events]
    Y = Y[:total_events]
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if len(X) == 0:
        print("[load_dataset] WARNING: zero usable samples.")
        return np.zeros((0, nChannels), np.float32), np.zeros((0, 4), np.float32), nChannels

    print(f"[load_dataset] nChannels={nChannels}, samples={len(X)}")
    return X, Y, nChannels

# ---------- training ----------
def train_inverse(npz_file, hidden=256, depth=3, lr=1e-3, epochs=50, batch=1024, min_sum=0.0, UseModel="",suffix="",seed=1337):
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("Initialized! Loading data...")
    if UseModel == "Cartesian": X, Y, C = load_dataset_cart(npz_file, min_sum=min_sum)
    elif UseModel == "Reduced": X, Y, C = load_dataset_reduced(npz_file, min_sum=min_sum)
    else: X, Y, C = load_dataset(npz_file, min_sum=min_sum)
    
    if len(X) == 0:
        raise ValueError("No samples found (all-zero occupancy or shape mismatch).")
    
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y)) # convert to tensor format
    dl = DataLoader(ds, batch_size=batch, shuffle=True) # create batches
    
    # Select training model, optimization function, and loss function
    if UseModel == "simple": 
        print("Using simple activation output (Cylindrical)")
        model = MLPInverse_simple(in_dim=C, hidden=hidden, depth=depth, out_dim=4).float()
        out_ckpt="inverse_mlp_s.pt"
        out_meta="inverse_meta_s.json"
    elif UseModel == "Reduced":
        print("Using Reduced Cylindrical activation output")
        model = MLPInverse_Reduced(in_dim=C, hidden=hidden, depth=depth, out_dim=2).float()
        out_ckpt=f"inverse_mlp_reduced{suffix}.pt"
        out_meta=f"inverse_meta_reduced{suffix}.json"
    elif UseModel == "Cartesian": 
        print("Using Cartesian activation output")
        model = MLPInverse_Cartesian(in_dim=C, hidden=hidden, depth=depth, out_dim=3).float()
        out_ckpt="inverse_mlp_cart.pt"
        out_meta="inverse_meta_cart.json"
    else: 
        print("Using Cylindrical activation output")
        model = MLPInverse(in_dim=C, hidden=hidden, depth=depth, out_dim=4).float()
        out_ckpt=f"inverse_mlp{suffix}.pt"
        out_meta=f"inverse_meta{suffix}.json"
    
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss() # sum of squared differences
    loss_graph = []
    tic()
    # Train!
    for ep in range(epochs):
        total = 0.0
        for xb, yb in dl:
            xb, yb = xb.float(), yb.float()
            opt.zero_grad()
            # Predicted error: stack together custom outputs from final layer
            pred = model(xb)
            if UseModel == "Cartesian": pred = torch.stack((pred[0],pred[1],pred[2]),dim=1)
            elif UseModel == "Reduced": pred = torch.stack((pred[0],pred[1]),dim=1)
            elif UseModel == "": pred = torch.stack((pred[0],pred[1],pred[2],pred[3]),dim=1)
            #print(type(stack),stack.shape)
            if pred[0,0] != pred[0,0]: break
            loss = loss_fn(pred, yb)

            # Backpropagation
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"epoch {ep+1}/{epochs}  loss={total/len(ds):.4e}")
        loss_graph.append(total/len(ds))
        toc()
        tic()
    print(f"hidden: {hidden}\n{loss_graph}")

    # Save trained weights
    torch.save(model.state_dict(), out_ckpt)
    meta = {
        "inputs": C, "hidden": hidden, "depth": depth,
        "rho_min": float(Y[:,0].min()), "rho_max": float(Y[:,0].max()),
        "phi_min": float(Y[:,1].min()), "phi_max": float(Y[:,1].max()),
        "z_min":  -3.374,  "z_max":  2.75,
    }
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print("saved", out_ckpt, out_meta)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Merged training data .npz (contains event hit occs, times, positions)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--UseModel", type=str,default="",help="Select which MLP structure to train")
    ap.add_argument("--hidden",type=int,default=256)
    ap.add_argument("--suffix", type=str,default="", help="Give unique names to output pt and json files")
    ap.add_argument("--min_sum", type=float, default=0.0, help="skip voxels with total p.e. <= min_sum")
    args = ap.parse_args()
    train_inverse(args.npz, epochs=args.epochs, batch=args.batch, hidden=args.hidden, lr=args.lr, min_sum=args.min_sum, suffix=args.suffix, UseModel=args.UseModel)
