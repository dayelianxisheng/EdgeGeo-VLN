import unittest
import torch
from edgegeo.local_global import LocalGlobalReadout
from edgegeo.ige import IGE, FIXED, TEXT, VISUAL, SHAPE
from edgegeo.geometry import describe_single_corridor, DepthFrame
from edgegeo.dune3d import Dune3D


class IGETest(unittest.TestCase):
    def test_queries(self):
        torch.manual_seed(61)
        x = torch.rand(3,51)
        bank = torch.randn(3,96,54)
        bank[:,:,53]=0
        bank[:2,:8,53]=1
        x[2]=0
        w = torch.randn(5,768)
        w[-1]=float('nan')
        mask=torch.tensor([1,1,1,1,0])
        nodes=torch.randn(3,768)
        for arm in IGE:
            model=LocalGlobalReadout(arm,768)
            self.assertEqual(sum(p.numel() for p in model.parameters()),13195)
            y=model(x,nodes,w,mask,bank)[0]
            self.assertEqual(y.detach().abs().sum().item(),0)
            with torch.no_grad():
                model.local_head.weight.normal_()
            y=model(x,nodes,w,mask,bank)[0]
            self.assertEqual(y[2].item(),0)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(torch.equal(y,model(x,nodes,-w,mask,bank)[0]),arm==FIXED)
            self.assertEqual(torch.equal(y,model(x,-nodes,w,mask,bank)[0]),arm!=VISUAL)
            y.sum().backward()
            self.assertTrue(all(v>0 for v in model.gradients().values()))
            self.assertEqual(model(x[:0],nodes[:0],w,mask,bank[:0])[0].numel(),0)

    def test_point_selection_and_masks(self):
        frame=DepthFrame(torch.full((1,64,64),.15),[0,0,0],0.,[0,1.25,0],90,0,10,True,4)
        dune=Dune3D([.1,.1,.75])
        for arm in IGE:
            bank=[]
            for length in [0.,1.,2.]:
                x,_=describe_single_corridor([0,0,0],[0,0,-length],frame,(),dune,
                                            corridor_only=True,point_bank=bank,bank_arm=arm)
            self.assertEqual(len(bank),3)
            self.assertEqual(bank[0].sum().item()+bank[1].sum().item(),0.)
            pts=bank[2][bank[2][:,-1].bool()]
            self.assertGreater(len(pts),0)
            self.assertTrue(torch.allclose(pts[:,:45].mean(0),x[0,0,:45]))
            self.assertEqual(pts[:,45:49].abs().sum().item()>0,arm not in (FIXED,TEXT))
            self.assertEqual(pts[:,49:53].abs().sum().item()>0,arm==SHAPE)
