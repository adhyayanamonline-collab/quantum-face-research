from model import torch,np,UNet,inputs,Path,json,time
@torch.no_grad()
def check():
    d=np.load('data.npz')
    assert len(set(d['names']))==len(d['names'])
    x=inputs(d['images'][-128:])
    truth=torch.tensor(d['masks'][-128:]).bool()
    net=UNet()
    net.load_state_dict(torch.load('amd_hybrid.pt',weights_only=True))
    net.eval()
    def predict():
        return torch.cat([net(t) for t in x.split(16)])[:,0].sigmoid()
    full=predict()
    hook=net.q.register_forward_hook(lambda m,a,b:torch.zeros_like(b))
    muted=predict()
    hook.remove()
    def dice(p):
        return 2*((p>=.5)&truth).sum().item()/((p>=.5).sum()+truth.sum()).item()
    stats=dict(dice=dice(full),zero_circuit_dice=dice(muted),changed_pixels=int(((full>=.5)!=(muted>=.5)).sum()),total_pixels=full.numel(),mean_probability_change=(full-muted).abs().mean().item())
    assert stats['changed_pixels']>0
    print(stats)
    Path('ablation.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__': check()
