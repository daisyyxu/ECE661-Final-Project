"""CPU tests for ablation masks, replay, differentiability and Member 1 recipe."""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch as mock_patch

import torch
from torch.utils.data import DataLoader

import ablation
from patch import overlay_patch, make_patch_mask
import untargeted


class AblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        self.replay=ablation.build_replay(steps=3,train_count=300,batch_size=128)

    def test_exact_and_approximate_areas(self):
        for size in (3,5,7,16):
            for shape in ("square","circular"):
                self.assertTrue(torch.equal(ablation.patch_mask(size,shape),make_patch_mask(size,shape)))
        self.assertEqual(int(ablation.patch_mask(7,"circular").sum()),29)
        self.assertEqual(int(ablation.patch_mask(16,"circular").sum()),172)
        self.assertEqual(int(ablation.patch_mask(9,"circular").sum()),49)
        self.assertEqual(int(ablation.patch_mask(19,"circular").sum()),253)
        self.assertEqual(100*(253-256)/256,-1.171875)
        # Independent pixel enumeration checks the extended circle rule.
        for size in (9,19):
            center=(size-1)/2
            expected=torch.tensor([[((y-center)**2+(x-center)**2<=center**2)
                                    for x in range(size)] for y in range(size)]).unsqueeze(0)
            self.assertTrue(torch.equal(expected,ablation.patch_mask(size,"circular")))

    def test_replay_order_and_branch_independence(self):
        loader=DataLoader(torch.arange(300),batch_size=128,shuffle=True,drop_last=True,
                          generator=torch.Generator().manual_seed(661))
        expected=[]
        while len(expected)<3:
            for indices in loader:
                expected.append(indices)
                if len(expected)==3:
                    break
        self.assertTrue(torch.equal(torch.stack(expected),self.replay["train_indices"].long()))
        rebuilt=ablation.build_replay(steps=3,train_count=300,batch_size=128)
        for name in self.replay:
            self.assertTrue(torch.equal(self.replay[name],rebuilt[name]))
        uniform=self.replay["train_uniforms"]
        before=ablation.positions_from_uniform(uniform,7)
        ablation.positions_from_uniform(uniform,16,"fixed")
        ablation.positions_from_uniform(uniform,19)
        self.assertTrue(torch.equal(before,ablation.positions_from_uniform(uniform,7)))
        for size in (3,5,7,9,16,19,32):
            coords=ablation.positions_from_uniform(uniform,size)
            self.assertTrue(bool(((coords>=0)&(coords<=32-size)).all()))
            self.assertTrue(torch.equal(ablation.positions_from_uniform(uniform,size,"fixed"),torch.full_like(coords,32-size)))

    def test_initialization_shared(self):
        for size in (7,9,16,19):
            first=ablation.initial_patch(self.replay,size)
            second=ablation.initial_patch(self.replay,size)
            self.assertTrue(torch.equal(first,second))
            first.zero_()
            self.assertFalse(torch.equal(first,second))
        self.assertTrue(torch.equal(ablation.initial_patch(self.replay,7),
                                    ablation.initial_patch(self.replay,9)[:,1:-1,1:-1]))

    def test_overlay_matches_existing_module(self):
        images=torch.rand(3,3,32,32,generator=torch.Generator().manual_seed(20))
        for size in (3,5,7,16):
            patch=ablation.initial_patch(self.replay,size)
            coords=torch.tensor([[0,0],[32-size,32-size],[1,2]])
            for shape in ("square","circular"):
                expected=torch.cat([overlay_patch(images[i:i+1],patch,shape=shape,position=tuple(pos)).images
                                    for i,pos in enumerate(coords.tolist())])
                actual=ablation.overlay_at(images,patch,coords,shape)
                self.assertTrue(torch.equal(actual,expected))

    def test_extended_overlay_range_boundaries_and_gradient(self):
        images=torch.rand(2,3,32,32,dtype=torch.float64,generator=torch.Generator().manual_seed(12))
        for size in (7,9,16,19):
            for shape in ("square","circular"):
                value=ablation.initial_patch(self.replay,size).double().requires_grad_(True)
                coords=torch.tensor([[0,0],[32-size,32-size]])
                result=ablation.overlay_at(images,value,coords,shape)
                expected=images.clone()
                local=ablation.patch_mask(size,shape).expand_as(value)
                full=torch.zeros((2,3,32,32),dtype=torch.bool)
                for i,(top,left) in enumerate(coords.tolist()):
                    block=expected[i,:,top:top+size,left:left+size]
                    expected[i,:,top:top+size,left:left+size]=torch.where(local,value,block)
                    full[i,:,top:top+size,left:left+size]=local
                self.assertTrue(torch.equal(result,expected))
                self.assertTrue(torch.equal(result[~full],images[~full]))
                self.assertEqual(result.dtype,images.dtype)
                self.assertEqual(result.device,images.device)
                self.assertEqual(result.shape,images.shape)
                self.assertTrue(bool(((result>=0)&(result<=1)).all()))
                loss=result.square().sum()
                loss.backward()
                self.assertTrue(bool(torch.isfinite(value.grad).all()))
                self.assertTrue(bool((value.grad[local]!=0).any()))
                self.assertFalse(bool((value.grad[~local]!=0).any()))
                for index in ((0,size//2,size//2),(0,0,0)):
                    epsilon=1e-5
                    plus=value.detach().clone(); minus=value.detach().clone()
                    plus[index]+=epsilon; minus[index]-=epsilon
                    numerical=(ablation.overlay_at(images,plus,coords,shape).square().sum()-
                               ablation.overlay_at(images,minus,coords,shape).square().sum())/(2*epsilon)
                    self.assertAlmostEqual(float(numerical),float(value.grad[index]),places=6)
                with self.assertRaises(ValueError):
                    ablation.overlay_at(images,value,torch.full((2,2),33-size),shape)

    def test_one_step_matches_member1_training_recipe(self):
        torch.manual_seed(11)
        model=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3072,10)).eval().requires_grad_(False)
        images=torch.rand(300,3,32,32)
        labels=torch.arange(300)%10
        size=7
        indices=self.replay["train_indices"][0].long()
        positions=ablation.positions_from_uniform(self.replay["train_uniforms"][0],size)
        initial=ablation.initial_patch(self.replay,size)
        original_rand=torch.rand

        def controlled_initialization(*dims,**kwargs):
            if dims==(3,size,size) and kwargs.get("requires_grad"):
                return initial.clone().requires_grad_(True)
            return original_rand(*dims,**kwargs)

        def controlled_overlay(batch,patch,**kwargs):
            return ablation.overlay_at(batch,patch,positions,"square")

        rng=torch.get_rng_state()
        with mock_patch.object(untargeted,"apply_eot",side_effect=controlled_overlay), \
             mock_patch.object(untargeted.torch,"rand",side_effect=controlled_initialization), \
             contextlib.redirect_stdout(io.StringIO()):
            expected=untargeted.train_patch(model,[(images[indices],labels[indices])],size,
                SimpleNamespace(seed=661,lr=.05,steps=1,log_every=100),torch.device("cpu"),lambda:None)
        torch.set_rng_state(rng)
        actual,_=ablation.optimize(model,(images,labels),self.replay,size,"square","random",
                                   steps=1,device="cpu",log=lambda _:None)
        torch.testing.assert_close(actual,expected,rtol=0,atol=1e-7)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--log",type=Path)
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(AblationTests)
    buffer=io.StringIO()
    result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    text=buffer.getvalue()
    print(text,end="")
    if args.log:
        if args.log.exists():
            raise SystemExit("Refusing to overwrite existing test evidence")
        args.log.parent.mkdir(parents=True,exist_ok=True)
        args.log.write_text(text)
    raise SystemExit(0 if result.wasSuccessful() else 1)
