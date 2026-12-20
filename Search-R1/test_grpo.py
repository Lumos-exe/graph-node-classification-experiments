import unittest
from types import SimpleNamespace

import torch
from grpo_utils import advantages, completion_stats, denominators, schedule, token_loss


class Objective(unittest.TestCase):
    def test_weighting(self):
        states = [dict(turns=[dict(ids=[1]*i)]) for i in range(1, 10)]
        self.assertEqual(list(denominators(states)), [72]*8+[18])
        x = torch.tensor([[0., 1., 0., 0., 1.], [1.]*5])
        expected = (x-x.mean(1,keepdim=True))/(x.std(1,keepdim=True)+1e-6)
        torch.testing.assert_close(torch.from_numpy(advantages(x)), expected)

    def test_gradient(self):
        logits = torch.arange(24, dtype=torch.float32).reshape(1,4,6).requires_grad_()
        ids = torch.tensor([[0,1,2,3,4]])
        def model(**kw):
            self.assertEqual(kw['logits_to_keep'],4)
            return SimpleNamespace(logits=logits)
        new,h = completion_stats(model,ids,3,True,chunk=2)
        dist = torch.distributions.Categorical(logits=logits[:,:3])
        expected = dist.log_prob(ids[:,2:])
        torch.testing.assert_close(new,expected)
        torch.testing.assert_close(h,dist.entropy())
        old = new.detach() + torch.tensor([[-1., 0., 1.]])
        ref = old + .2
        actual = token_loss(new,old,ref,h,-1.,.2,.001)
        delta = ref-expected
        target = (expected-old).exp().clamp_min(.8) + .001*((delta.exp()-delta-1).clamp(-10,10)-dist.entropy())
        torch.testing.assert_close(actual,target)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                                   torch.autograd.grad(target.sum(), logits)[0])

    def test_warmup_resume(self):
        def setup():
            opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))],lr=1e-6)
            return opt,schedule(opt,119)
        opt,sch = setup()
        for b in range(35):
            if b == 12:
                fresh,restored = setup()
                restored.load_state_dict(sch.state_dict())
                fresh.load_state_dict(opt.state_dict())
                opt,sch = fresh,restored
            self.assertEqual(sch.last_epoch,b)
            self.assertAlmostEqual(opt.param_groups[0]['lr'],1e-6*min(1,b/33),places=15)
            for _ in range(4):
                opt.step()
            sch.step()
