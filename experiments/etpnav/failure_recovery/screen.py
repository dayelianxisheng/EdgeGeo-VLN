"""Greedy online training for history rankers and same-prefix outcome training for abstention."""
import math
import torch
from torch.nn import functional as F
from .paired import PairedBatch, signature
from edgegeo.methods.recovery_screen import teacher_distribution


class BenefitPair(PairedBatch):
    """Probe first eligible alarm; otherwise the peak eligible margin for train coverage."""
    def __init__(self,cut):
        super().__init__()
        self.cut=cut

    def act(self, ep, step, graph, current, orientation, ids, raw, decision, native):
        if not self.factual:
            if ep in self.changed or ep in self.rejected or ep not in self.proposals:
                return native
            target=self.proposals[ep]
            if (step>=len(self.prefix[ep]) or
                    signature(graph,current,orientation,ids,raw.tolist())!=self.prefix[ep][step]):
                self.rejected.add(ep)
                return native
            if step == target["step"]:
                if decision is not None:
                    selected=decision.route()[0]
                    if ids[selected] == target["move"]:
                        self.changed[ep]=decision.payoff
                        return selected
                self.rejected.add(ep)
            return native
        if step==0:
            self.ids.append(ep)
        self.prefix[ep].append(signature(graph,current,orientation,ids,raw.tolist()))
        if decision is not None:
            margin=decision.diagnostics["smoothed_margin"]
            prior=self.proposals.get(ep)
            if not prior or (prior["margin"]<=self.cut and margin>prior["margin"]):
                selected=decision.route()[0]
                self.proposals[ep]=dict(step=step,margin=margin,alarm=margin>self.cut,
                                        native=ids[native],move=ids[selected])
        return native


def collect_benefits(t,write):
    t.pair=pair=BenefitPair(t.options["threshold"])
    t.stat_eps={}
    with torch.no_grad():
        t.rollout("eval")
    before={str(i):v for i,v in t.stat_eps.items()}
    pair.factual=False
    t.stat_eps={}
    t.rollout("eval")
    after={str(i):v for i,v in t.stat_eps.items()}
    t.pair=None
    if set(pair.ids)!=before.keys() or before.keys()!=after.keys() or len(pair.ids)!=len(before):
        raise RuntimeError("Mismatched native and probe ids")
    t.rollout_ids.extend(pair.ids)
    for ep in pair.ids:
        row=dict(episode=ep,native=before[ep],retry=after[ep],proposal=pair.proposals.get(ep))
        if ep in pair.changed:
            gain=int(after[ep]["success"])-int(before[ep]["success"])
            t.examples.append((pair.changed[ep],gain+1))
            t.counts[("broken","tied","rescued")[gain+1]]+=1
            t.counts["alarm_probes" if pair.proposals[ep]["alarm"] else "peak_probes"]+=1
            row.update(status="matched",gain=gain)
        else:
            t.counts["unmatched"]+=1
            row.update(status="unmatched")
        write(t.output/"pairs.jsonl",row,True)


def history_label(t,i,graph,ids,decision,teacher):
    if teacher<=0 or len(decision.indices)<2:
        return
    # Use realized train-only candidate endpoints. Eval has no ghost_real_pos.
    distances=[]
    for j in decision.indices:
        positions=graph.ghost_real_pos[ids[j]]
        distances.append(min(float(t.envs.call_at(i,"point_dist_to_goal",{"pos":p})) for p in positions))
    if not all(math.isfinite(d) and d>=0 for d in distances):
        t.counts["invalid_geodesic"]+=1
        return
    target=teacher_distribution(distances)
    scores=decision.logits[1:]
    t.examples.append((scores,scores.new_tensor(target)))
    t.counts["cross_fork" if len(set(decision.fronts))>1 else "within_fork"]+=1


def objective(examples,mode):
    if mode=="moon_keep":
        values,labels=zip(*examples)
        return F.cross_entropy(torch.stack(values),torch.tensor(labels,device=values[0].device))
    return torch.stack([-(scores.log_softmax(0)*y).sum() for scores,y in examples]).mean()
