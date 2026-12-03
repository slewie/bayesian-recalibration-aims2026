"""Finite Bayesian task-reliability/ability model, fixed before H22 results.

Unlike a fitted intercept, integrate ability and model uncertainty; evidence
can disable or reverse task ranking. All priors fixed, no training feedback.
"""
import math
from functools import lru_cache

SLOPES=(-1.,0.,.5,1.,2.)
SIGNED_PRIOR=(.05,.15,.20,.50,.10)
POSITIVE_PRIOR=(0.,.15,.20,.55,.10)


def logit(p):
    p=max(.001,min(.999,float(p)))
    return math.log(p/(1-p))


def sigmoid(z):
    if z>=0:
        return 1/(1+math.exp(-z))
    e=math.exp(z)
    return e/(1+e)


@lru_cache(maxsize=256)
def posterior(base_probabilities,labels,signed=True):
    if len(base_probabilities)!=len(labels) or any(y not in (0,1) for y in labels):
        raise ValueError('One binary label required for each acquired input')
    prior=SIGNED_PRIOR if signed else POSITIVE_PRIOR
    # Discrete Gaussian quadrature on [-8,8], spacing .2, sigma=1.5.
    grid=[i/5 for i in range(-40,41)]
    ability_weights=[math.exp(-.5*(d/1.5)**2) for d in grid]
    norm=sum(ability_weights)
    logits=[logit(p) for p in base_probabilities]
    states=[]
    for slope,weight in zip(SLOPES,prior):
        if not weight:
            continue
        for delta,ability_weight in zip(grid,ability_weights):
            score=math.log(weight*ability_weight/norm)
            for z,y in zip(logits,labels):
                x=slope*z+delta
                # Stable Bernoulli log likelihood, never multiply tiny masses.
                score+=y*x-max(x,0)-math.log1p(math.exp(-abs(x)))
            states.append((slope,delta,score))
    top=max(row[2] for row in states)
    weights=[math.exp(row[2]-top) for row in states]
    total=sum(weights)
    return tuple((s,d,w/total) for (s,d,_),w in zip(states,weights))


def forecast(query_probability,base_probabilities,labels,signed=True):
    # Explicit identity convention at zero labels, identical to submitted
    # Qwen. Nonzero budgets use the full posterior predictive, not a MAP fit.
    if not labels:
        return float(query_probability)
    states=posterior(tuple(map(float,base_probabilities)),tuple(map(int,labels)),signed)
    z=logit(query_probability)
    return sum(w*sigmoid(s*z+d) for s,d,w in states)


def slope_masses(base_probabilities,labels,signed=True):
    states=posterior(tuple(map(float,base_probabilities)),tuple(map(int,labels)),signed)
    return {s:sum(w for a,_,w in states if a==s) for s in SLOPES}
