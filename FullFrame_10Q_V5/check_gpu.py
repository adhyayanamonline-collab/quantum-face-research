from model import *
torch.manual_seed(800)
q=Gate().q
x=torch.randn(4,10,requires_grad=True)
grad=torch.randn(4,3)
y=q(x)
assert y.shape==(4,3) and y.abs().max()<=1.001
(y*grad).sum().backward()
with torch.no_grad():
    for p in (x,q.weights):
        v=torch.randn_like(p);v/=v.norm()
        expected=(p.grad*v).sum()
        original=p.clone()
        p.copy_(original+.005*v);plus=q(x)
        p.copy_(original-.005*v);minus=q(x)
        p.copy_(original)
        fd=((plus-minus)*grad).sum()/.01
        print('analytic',float(expected),'finite difference',float(fd))
        assert abs(expected-fd)<.001
