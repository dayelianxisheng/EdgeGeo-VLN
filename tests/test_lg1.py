import unittest
from types import SimpleNamespace
import torch
from edgegeo.lg1 import LG1, RELATIVE, CONFIDENCE, direct_group, transform, position_features
from edgegeo.local_global import LocalGlobalReadout
from edgegeo.local_map import hybrid_scores
from edgegeo.geometry import describe_single_corridor
from edgegeo.dune3d import Dune3D

class LG1Test(unittest.TestCase):
    def test_protected_mass(self):
        raw = torch.tensor([[0., 2., 1., 1.8], [0., 1., 2., 3.], [4., 1., 2., 3.]])
        direct = torch.tensor([[1, 1, 0]]*3).bool()
        allowed = direct_group(raw, direct)
        self.assertEqual(allowed.tolist(), [[True, True, False], [False]*3, [False]*3])
        delta = torch.tensor([[-5., -3., 0.]] * 3, requires_grad=True)
        z = hybrid_scores(raw, raw[:, 1:]+delta, allowed)
        self.assertTrue(torch.allclose(z.softmax(1)[:, [0,3]],raw.softmax(1)[:, [0,3]]))
        self.assertTrue(torch.equal(z[1:],raw[1:]))
        self.assertGreater(z[0,2],z[0,1])
        z[:,1].sum().backward()
        self.assertTrue(delta.grad[0,0]>0 and not delta.grad[1:].count_nonzero())

    def test_relative_and_confidence(self):
        x=torch.zeros(3,51)
        x[0,0],x[1,0]=1.,2.
        x[0,48],x[1,47]=1.,1.
        z=transform(x,RELATIVE)
        self.assertEqual(z[:,0].tolist(),[-1.,1.,0.])
        self.assertFalse(transform(x[:1],RELATIVE).any())
        self.assertTrue(torch.equal(transform(x,CONFIDENCE)[:,0],torch.tensor([1.,1.,0.])))
        self.assertTrue(torch.isfinite(transform(x*0,RELATIVE)).all())

    def test_zero_and_grad(self):
        for arm,n in zip(LG1,(51,51,51,56,56)):
            net=LocalGlobalReadout(arm,4)
            self.assertEqual(sum(p.numel() for p in net.parameters()),n)
            geo=torch.rand(3,n)
            l,g=net(geo,torch.rand(3,4),torch.rand(3,4),torch.ones(3))
            self.assertFalse(l.detach().ne(0).any() or g.detach().ne(0).any())
            l[0].backward()
            self.assertTrue(net.local_head.weight.grad.abs().sum()>0)

    def test_spatial(self):
        half=[.1,.1,.7]
        frame=SimpleNamespace(points=torch.tensor([[.15,.5,-.25],[-.32,.5,-1.8]]),
                              point_views=torch.tensor([0,0]),forward=torch.tensor([[0.,0.,-1.]]),
                              visibility=lambda *a,**kw:torch.ones(27).bool())
        args=([0,0,0],[0,0,-2],frame,(),Dune3D(half))
        base=describe_single_corridor(*args,corridor_only=True)[0]
        x=describe_single_corridor(*args,corridor_only=True,with_position=True)[0]
        self.assertTrue(torch.equal(x[:,:,:51],base))
        v=x[0,0,51:]
        self.assertTrue(torch.allclose(v[:4],torch.tensor([.125,1/3,.125,1.])))
        self.assertGreater(v[4],0.)
        frame.points=frame.points[:0]
        frame.point_views=frame.point_views[:0]
        x=describe_single_corridor(*args,corridor_only=True,with_position=True)[0]
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(x[0,0,54],1.)

    def test_skip_only_initial_blind_zone(self):
        from edgegeo.geometry import DepthFrame
        f=DepthFrame(torch.full((1,256,256),.9),[0.,0.,0.],0.,[0.,1.25,0.],90,0,10,True,stride=4)
        args=([0,0,0],[0,0,-3],f,(),Dune3D([.1,.1,.75]))
        x=describe_single_corridor(*args,corridor_only=True,with_position=True)[0]
        y=describe_single_corridor(*args,corridor_only=True,with_position=True,fov_prefix=True)[0]
        self.assertEqual(x[0,0,54],0)
        self.assertAlmostEqual(y[0,0,54].item(),8/9,places=6)
        self.assertTrue(torch.equal(x[:,:,:54],y[:,:,:54]))
        self.assertTrue(torch.equal(x[:,:,55],y[:,:,55]))
        empty=torch.empty(0)
        projectable=torch.ones(9,3,dtype=torch.bool)
        projectable[0]=False
        visible=projectable.clone()
        visible[3]=False
        def get(v,p):
            return position_features(empty,empty,empty,1.,1.,v,p)[3].item()
        self.assertAlmostEqual(get(visible,projectable),2/9,places=6)
        visible[1]=False
        self.assertEqual(get(visible,projectable),0.)
        self.assertEqual(get(visible,projectable & False),0.)
