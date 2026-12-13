"""Probability Rivers: conditional flow matching on three synthetic 2D targets."""
import argparse, base64, gzip, hashlib, json, math, pathlib, time
import numpy as np
import torch
from torch import nn
NAMES = ["spiral", "rings", "petals"]
TITLES = ["Twin spiral", "Concentric rings", "Eight petals"]

class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6,128), nn.SiLU(), nn.Linear(128,128),
            nn.SiLU(), nn.Linear(128,128), nn.SiLU(), nn.Linear(128,2))
    def forward(self,x,t,k):
        return self.net(torch.cat((x,t,torch.nn.functional.one_hot(k,3).to(x.dtype)),dim=1))

def target(k):
    n=len(k); dev=k.device
    a=torch.rand(n,device=dev)*2*math.pi
    u=torch.rand(n,device=dev)
    j=torch.randint(0,2,(n,),device=dev)
    theta=0.35+u*2.15*math.pi+j*math.pi
    r=0.22+1.95*u
    spiral=torch.stack((r*theta.cos(),r*theta.sin()),1)
    r=torch.tensor([0.65,1.35,2.1],device=dev)[torch.randint(0,3,(n,),device=dev)]
    rings=torch.stack((r*a.cos(),r*a.sin()),1)
    phi=torch.randint(0,8,(n,),device=dev)*math.pi/4
    r=1.8+0.23*torch.randn(n,device=dev)
    phi=phi+0.10*torch.randn(n,device=dev)
    petals=torch.stack((r*phi.cos(),r*phi.sin()),1)
    y=torch.where((k==0)[:,None],spiral,torch.where((k==1)[:,None],rings,petals))
    return y+0.065*torch.randn_like(y)

def loss(model,batch,device):
    k=torch.randint(0,3,(batch,),device=device)
    x0=torch.randn(batch,2,device=device); x1=target(k)
    t=torch.rand(batch,1,device=device)
    xt=(1-t)*x0+t*x1
    return (model(xt,t,k)-(x1-x0)).square().mean()

@torch.no_grad()
def integrate(model,x,k,steps,record=False):
    h=1/steps
    logp=-math.log(2*math.pi)-0.5*x.square().sum(1)
    xs=[x.clone()]; logs=[logp.clone()]
    def f(x,t):
        v=model(x,t,k)
        # Central differences of the two diagonal Jacobian entries.
        e=0.002
        a=torch.tensor([e,0],device=x.device); b=torch.tensor([0,e],device=x.device)
        div=((model(x+a,t,k)-model(x-a,t,k))[:,0]+(model(x+b,t,k)-model(x-b,t,k))[:,1])/(2*e)
        return v, -div
    for i in range(steps):
        t=x.new_full((len(x),1),i*h)
        v,d=f(x,t); w,e=f(x+0.5*h*v,t+0.5*h)
        x=x+h*w; logp=logp+h*e
        if record:
            xs.append(x.clone()); logs.append(logp.clone())
    return (torch.stack(xs,1),torch.stack(logs,1)) if record else x

def sw(a,b):
    angles=torch.arange(128,device=a.device)*math.pi/128
    dirs=torch.stack((angles.cos(),angles.sin()))
    return float(( (a@dirs).sort(dim=0).values-(b@dirs).sort(dim=0).values ).abs().mean())

def encode(x,scale):
    q=torch.round(x*scale)
    assert torch.isfinite(q).all() and q.abs().max()<32767, "quantization range"
    return base64.b64encode(q.cpu().numpy().astype("<i2").tobytes()).decode("ascii")

def export_cover(out,paths):
    # Actual model paths, orthographic projection of (x,y,t); no illustration.
    x=paths.cpu().numpy()
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 480" role="img" aria-label="Computed twin spiral flow trajectories">','<rect width="800" height="480" fill="#090c13"/>']
    for i,p in enumerate(x[::3]):
        pts=[]
        for j,(a,b) in enumerate(p):
            t=j/(len(p)-1)
            pts.append(f'{400+75*(.83*a-.55*b):.1f},{395-270*t+37*(.55*a+.83*b):.1f}')
        hue=172+int(95*i/max(1,len(x[::3])-1))
        parts.append(f'<polyline fill="none" stroke="hsl({hue},75%,65%)" stroke-opacity=".38" stroke-width="1" points="{" ".join(pts)}"/>')
    parts+=['<text x="25" y="38" fill="#c9d4df" font-family="monospace" font-size="13" letter-spacing="3">002 / PROBABILITY RIVERS</text>','<text x="25" y="451" fill="#8196a7" font-family="monospace" font-size="11">t = 0  /  GAUSSIAN</text>','</svg>']
    (out/"cover.svg").write_text("".join(parts))

def main():
    p=argparse.ArgumentParser(); p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--steps",type=int,default=3600); p.add_argument("--particles",type=int,default=512)
    p.add_argument("--frames",type=int,default=65); p.add_argument("--seed",type=int,default=515)
    p.add_argument("--out",type=pathlib.Path,default=pathlib.Path("/output")); args=p.parse_args()
    assert args.steps>=1 and args.particles>=32 and args.frames>=3
    torch.manual_seed(args.seed); torch.set_num_threads(2)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else "cpu" if args.device=="auto" else args.device)
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    model=Velocity().to(device); opt=torch.optim.AdamW(model.parameters(),lr=0.001)
    start=time.time(); history=[]; accum=0
    for i in range(args.steps):
        opt.zero_grad(set_to_none=True); l=loss(model,1024,device); l.backward(); opt.step()
        accum+=float(l.detach())
        if (i+1)%300==0 or i+1==args.steps:
            n=(i%300)+1
            with torch.no_grad(): val=float(loss(model,4096,device))
            row={"step":i+1,"train_mse":accum/n,"validation_mse":val}
            history.append(row); accum=0; print(json.dumps(row),flush=True)
        if i+1==int(args.steps*.75):
            for g in opt.param_groups:g["lr"]=0.0003
    model.eval(); results=[]
    for i,name in enumerate(NAMES):
        k=torch.full((args.particles,),i,device=device,dtype=torch.long)
        x0=torch.randn(args.particles,2,device=device)
        paths,logs=integrate(model,x0,k,args.frames-1,True)
        ref=target(k)
        assert torch.isfinite(paths).all() and torch.isfinite(logs).all()
        # Independent held-out 2048-particle evaluation.
        kk=torch.full((2048,),i,device=device,dtype=torch.long)
        x=torch.randn(2048,2,device=device); y=target(kk)
        end=integrate(model,x,kk,64); fine=integrate(model,x,kk,128)
        before=sw(x,y); after=sw(end,y); floor=sw(target(kk),y)
        convergence=float((end-fine).norm(dim=1).mean())
        scale=4096; ds=512
        data={"schema":1,"target":name,"particles":args.particles,"frames":args.frames,
              "position_scale":scale,"log_density_scale":ds,"positions":encode(paths,scale),
              "log_density":encode(logs,ds),"reference":encode(ref,scale),
              "layout":"particle-major, frame-major, xy; signed little-endian int16"}
        payload=gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False).encode(),mtime=0)
        filename=name+".json.gz"; (out/filename).write_bytes(payload)
        row={"name":name,"title":TITLES[i],"baseline_sw1":before,"generated_sw1":after,"target_sampling_sw1":floor,
             "integration_refinement_mean_l2":convergence,"max_abs_coordinate":float(paths.abs().max()),"sha256":hashlib.sha256(payload).hexdigest()}
        results.append(row); print(json.dumps(row),flush=True)
        if i==0:export_cover(out,paths)
    summary={"schema":1,"method":"Conditional flow matching; independent Gaussian-target pairs; straight-line training interpolants; midpoint ODE integration","seed":args.seed,"device":str(device),"torch":str(torch.__version__),"training_steps":args.steps,"batch_size":1024,"particles":args.particles,"frames":args.frames,"history":history,"targets":results,"elapsed_seconds":time.time()-start,
    "density_method":"log p0 minus integrated divergence, central differences epsilon=0.002; approximate model density, not target density","evaluation":"Sliced W1, 128 fixed projection angles, 2048 fresh samples per distribution; sampling reference is independent target-target comparison"}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    torch.save(model.state_dict(),out/"velocity.pt")
    print("EXPORT COMPLETE",flush=True)
if __name__=="__main__":main()
