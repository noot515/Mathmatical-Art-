"""Train a 2D MNIST VAE and export a decoded manifold for the gallery."""
import argparse, base64, gzip, hashlib, json, math, os, pathlib, struct, time, urllib.request
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FILES = {
    "train-images-idx3-ubyte.gz": ("f68b3c2dcbeaaa9fbdd348bbdeb94873", 60000),
    "t10k-images-idx3-ubyte.gz": ("9fb629c4189551a2d022fa330f9573f3d", 10000),
}
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU())
        self.mu = nn.Linear(128,2)
        self.logvar = nn.Linear(128,2)
        self.dec = nn.Sequential(nn.Linear(2,128),nn.SiLU(),nn.Linear(128,256),nn.SiLU(),nn.Linear(256,784))
    def encode(self,x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h).clamp(-12,8)
    def decode(self,z):
        return self.dec(z).sigmoid()
    def forward(self,x):
        mu, lv = self.encode(x)
        z = mu + torch.exp(.5*lv)*torch.randn_like(mu)
        return self.dec(z), mu, lv

def load_images(name, cache):
    digest, count = FILES[name]
    for p in [cache/name, pathlib.Path("/data")/name, pathlib.Path("/data/MNIST/raw")/name]:
        if p.is_file():
            raw = p.read_bytes()
            if hashlib.md5(raw).hexdigest() == digest:
                break
    else:
        raw = None
        for mirror in MIRRORS:
            try:
                with urllib.request.urlopen(mirror+name, timeout=15) as response:
                    data = response.read(20_000_000)
                if hashlib.md5(data).hexdigest() != digest:
                    raise ValueError("MNIST checksum mismatch")
                raw = data
                cache.mkdir(parents=True, exist_ok=True)
                (cache/name).write_bytes(raw)
                break
            except Exception as exc:
                print("MNIST mirror unavailable:", type(exc).__name__, str(exc)[:140], flush=True)
        if raw is None:
            raise RuntimeError("Could not access verified MNIST data. Supply original gzip files in cache or /data.")
    uncompressed = gzip.decompress(raw)
    magic,n,h,w = struct.unpack(">4I",uncompressed[:16])
    assert (magic,n,h,w) == (2051,count,28,28)
    assert len(uncompressed) == 16+n*h*w
    return torch.from_numpy(np.frombuffer(uncompressed,dtype=np.uint8,offset=16).copy().reshape(n,784))

def loss_fn(logits,x,mu,lv):
    bce = F.binary_cross_entropy_with_logits(logits,x,reduction="sum")
    kl = -.5*(1+lv-mu.square()-lv.exp()).sum()
    return (bce+kl)/x.shape[0], bce.detach(), kl.detach()

def train(model, train_x, test_x, device, epochs, seed):
    opt = torch.optim.Adam(model.parameters(),lr=1e-3)
    rng = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        total=0.
        for idx in torch.randperm(len(train_x),generator=rng).split(512):
            x = train_x[idx].to(device=device,dtype=torch.float32)/255
            opt.zero_grad(set_to_none=True)
            logits,mu,lv = model(x)
            loss,_,_ = loss_fn(logits,x,mu,lv)
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        model.eval()
        val_bce=val_kl=0.
        with torch.no_grad():
            for block in test_x.split(512):
                x=block.to(device=device,dtype=torch.float32)/255
                logits,mu,lv=model(x)
                _,b,k=loss_fn(logits,x,mu,lv)
                val_bce+=b.item(); val_kl+=k.item()
        record={"epoch":epoch+1,"train_neg_elbo":round(total/len(train_x),4),"test_neg_elbo_mc":round((val_bce+val_kl)/len(test_x),4),"test_bce_mc":round(val_bce/len(test_x),4),"test_kl":round(val_kl/len(test_x),4)}
        history.append(record)
        print(json.dumps(record),flush=True)
    return history

@torch.no_grad()
def export(model, device, n, extent, history, seed, out):
    model.eval()
    axis=torch.linspace(-extent,extent,n)
    z=torch.cartesian_prod(axis,axis).to(device)
    def decode(points):
        return torch.cat([model.decode(b).cpu() for b in points.split(256)])
    X=decode(z)
    centered=X-X.mean(0)
    cov=centered.T@centered
    values,vectors=torch.linalg.eigh(cov)
    basis=vectors[:,-3:].flip(1)
    # Fix arbitrary PCA signs using each loading's largest absolute component.
    for j in range(3):
        if basis[basis[:,j].abs().argmax(),j]<0: basis[:,j]*=-1
    Y=centered@basis
    ratio=values[-3:].flip(0)/values.clamp_min(0).sum()
    eps=.025
    a=torch.tensor([eps,0.],device=device); b=torch.tensor([0.,eps],device=device)
    du=(decode(z+a)-decode(z-a))/(2*eps)
    dv=(decode(z+b)-decode(z-b))/(2*eps)
    g11=(du*du).sum(1); g22=(dv*dv).sum(1); g12=(du*dv).sum(1)
    area=(g11*g22-g12.square()).clamp_min(0).sqrt()
    # Small grayscale previews are exact pooled decoder means, quantized to 8 bits.
    previews=(F.avg_pool2d(X.reshape(-1,1,28,28),2)*255).round().clamp(0,255).to(torch.uint8).numpy()
    assert Y.shape==(n*n,3) and previews.shape==(n*n,1,14,14)
    assert torch.isfinite(Y).all() and torch.isfinite(area).all()
    assert 0 < ratio.sum() <= 1.00001 and area.max()>0
    data={"schema":1,"dataset":"MNIST","seed":seed,"grid":n,"extent":extent,"latent_dim":2,
          "observation_dim":784,"preview_size":14,"coordinates":np.round(Y.numpy(),5).tolist(),
          "area":np.round(area.numpy(),5).tolist(),"previews":base64.b64encode(previews.tobytes()).decode("ascii"),
          "pca_variance_ratio":ratio.tolist(),"epochs":len(history),"history":history,
          "metric_method":"central finite differences in 784D; epsilon=0.025",
          "device":str(device),"training_count":60000,"test_count":10000}
    out.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(data,separators=(",",":"),allow_nan=False).encode()
    (out/"manifold.json.gz").write_bytes(gzip.compress(payload,compresslevel=9,mtime=0))
    torch.save(model.state_dict(),out/"vae.pt")
    summary={k:v for k,v in data.items() if k not in ("coordinates","area","previews")}
    summary["vertices"]=n*n; summary["faces"]=2*(n-1)**2
    summary["local_area_range"]=[float(area.min()),float(area.max())]
    summary["data_sha256"]=hashlib.sha256((out/"manifold.json.gz").read_bytes()).hexdigest()
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("EXPORT",json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--grid",type=int,default=45)
    p.add_argument("--extent",type=float,default=3.)
    p.add_argument("--seed",type=int,default=515)
    p.add_argument("--cache",type=pathlib.Path,default=pathlib.Path("data"))
    p.add_argument("--out",type=pathlib.Path,default=pathlib.Path("output"))
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=p.parse_args()
    assert 1<=args.epochs<=100 and 9<=args.grid<=101 and 0<args.extent<=6
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else "cpu" if args.device=="auto" else args.device)
    print("Training on",device,"torch",torch.__version__,flush=True)
    train_x=load_images("train-images-idx3-ubyte.gz",args.cache)
    test_x=load_images("t10k-images-idx3-ubyte.gz",args.cache)
    model=VAE().to(device)
    history=train(model,train_x,test_x,device,args.epochs,args.seed)
    export(model,device,args.grid,args.extent,history,args.seed,args.out)

if __name__=="__main__":
    main()
