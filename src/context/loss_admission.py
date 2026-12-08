"""Meaningful edge/gradient/state checks on the remote runtime only."""
import torch
from query_contrastive import QueryMemory
from support import RUN,save


def main():
    torch.manual_seed(2026)
    memory=QueryMemory(9,4,8,.2)
    empty=torch.empty(0,8,requires_grad=True)
    memory.loss(empty,torch.empty(0,dtype=torch.long)).backward()
    keys=torch.eye(8)[:3]
    memory.insert(keys,torch.arange(3))
    x=(keys+.1*torch.randn_like(keys)).requires_grad_()
    correct=memory.loss(x,torch.arange(3))
    incorrect=memory.loss(x,torch.tensor([1,2,0]))
    assert correct < incorrect and torch.isfinite(correct)
    correct.backward();assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    assert not memory.bank.requires_grad and not list(memory.parameters())
    memory.insert(torch.ones(8,8),torch.zeros(8,dtype=torch.long))
    assert memory.counts.tolist()==[4,1,1,0,0,0,0,0,0]
    clone=QueryMemory(9,4,8,.2);clone.load_state_dict(memory.state_dict(),strict=True)
    assert all(torch.equal(v,clone.state_dict()[k]) for k,v in memory.state_dict().items())
    save(RUN/'loss_admission.json',dict(status='passed',finite_student_grad=True,no_trainable_memory=True,
         empty_zero_connected=True,correct_lower_than_wrong=True,fifo_roundtrip=True,quality_claim=False))


if __name__=='__main__':main()
