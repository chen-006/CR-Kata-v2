"""Stateless, one-seat CR-Kata-v2 sampling. Dependencies: NumPy and PyTorch.

Use sample_action(actor, words, effects, rng_state, settings) with the released
Apex18MActor and the state from init_seat_rng(). All decision inputs are public.
The optional evaluation adapter is imported only by the local Wave-3 harness.
"""
from __future__ import annotations
from dataclasses import dataclass,astuple
from base64 import urlsafe_b64encode,urlsafe_b64decode
import math,struct
import numpy as np
import torch

@dataclass(frozen=True)
class Settings:
    # Gate slope and pivot in log-odds, intercept, option and placement temperatures,
    # spell preference, full-mana correction, reserve, spell tie-break and lethal test.
    g:float=1.
    p:float=-1.5
    b:float=0.
    o:float=.5
    t:float=.5
    s:float=.5
    f:float=0.
    u:float=0.
    q:float=0.
    rank:float=0.
    finish:float=0.

    def __post_init__(self):
        if not all(math.isfinite(x) and abs(x)<=20 for x in astuple(self)):
            raise ValueError('Invalid settings')
        if min(self.g,self.o,self.t,self.s)<=0 or self.finish not in (0.,1.,2.):
            raise ValueError('Invalid temperature or option')

    def encode(self):
        values=[round(x*100) for x in astuple(self)]
        if any(abs(a-b/100)>1e-6 for a,b in zip(astuple(self),values)):raise ValueError('Use .01 resolution')
        return 'z'+urlsafe_b64encode(struct.pack('<11h',*values)).decode('ascii').rstrip('=')

    @classmethod
    def decode(cls,code):
        if not code.startswith('z'):raise ValueError('Expected canonical settings code')
        data=urlsafe_b64decode(code[1:]+'==')
        out=cls(*(x/100 for x in struct.unpack('<11h',data)))
        if out.encode()!=code:raise ValueError('Non-canonical settings')
        return out

def _split(state):
    mask=(1<<64)-1
    state=(int(state)+0x9E3779B97F4A7C15)&mask
    z=state
    z=((z^(z>>30))*0xBF58476D1CE4E5B9)&mask
    z=((z^(z>>27))*0x94D049BB133111EB)&mask
    return state,(z^(z>>31))&mask

def _public(w,e):
    if (not isinstance(w,np.ndarray) or not isinstance(e,np.ndarray) or w.shape!=(3712,)
            or e.shape!=(4,576,4) or w.dtype.str!='<u4' or e.dtype.str!='<u4'):
        raise ValueError('Expected a single Schema 4.2 public packet')
    if w[88:104].any() or w[3200:].any() or (w[368:384]!=0xffffffff).any():
        raise ValueError('Private fields are forbidden')
    f,pr=int(w[176]),int(w[178])
    if (f&(1<<18)) or (pr&(1<<16)) or ((pr>>8)&255,(pr>>4)&3)!=(60,1):
        raise ValueError('Wrong ghost configuration')
    legal=np.array([bool(f&(1<<i)) for i in range(6)])
    cells=np.unpackbits(w[104:176].view('u1'),bitorder='little').reshape(4,576).astype(bool)
    if not np.array_equal(cells.any(-1),legal[:4]) or e[~cells].any():
        raise ValueError('Inconsistent public action masks')
    return legal,cells

def gate_logits(z,legal,flags,mana,cfg):
    """First decide how much mass to play. Sharpen the conditional slot separately."""
    x=torch.from_numpy(np.array(z,dtype='<f4',copy=True))
    if not legal.any():return x
    mask=torch.from_numpy(legal)
    base=x[1:].masked_fill(~mask,-1.e9)
    lse=torch.logsumexp(base,0)
    if cfg.f:
        adjust=torch.tensor([cfg.f if flags&(4096<<i) else 0. for i in range(4)]+[0.,0.],dtype=torch.float32)
        base=base+adjust
    opt=(base/cfg.o).masked_fill(~mask,-1.e9)
    shift=opt-torch.logsumexp(opt,0)+lse
    if cfg.g!=1 or cfg.b or cfg.u or cfg.q:
        m=mana*.0001
        corr=cfg.b+cfg.u*min(1.,max(0.,(m-9.2)/.7))+cfg.q*min(1.,max(-1.,(m-6.)/3.))
        x[0]-=(cfg.g-1.)*(lse-x[0]-cfg.p)+corr
    x[1:]=shift.masked_fill(~mask,-1.e9)
    return x

def _feature(w,row,col):
    half=(int(w[384+32*row+col//2])>>(16*(col%2)))&65535
    return struct.unpack('<f',struct.pack('<I',half<<16))[0]

def _finish(w,e,tile,legal,cells,mode=1):
    """Only near the target centre. The Oracle reports effective tower damage/500.
    Values are quantized to 1/32, so this is a prediction, never a guaranteed kill.
    """
    f=int(w[176])
    spell=(f>>12)&f&15
    if not spell:return None
    overtime=bool(w[385]&65535)
    # Before sudden death, do not spend an entire defensive reserve to
    # finish a tower that may fall naturally. During the closing seconds
    # of regulation a guaranteed lead is valuable as well.
    remaining=round(_feature(w,0,0)*3600.)
    if not overtime and remaining>145 and int(w[184])>650:return None
    clock=round(_feature(w,0,41)*6000.)
    if not clock:return None
    chain=mode>=2 and spell.bit_count()>1
    near_time=mode>=2 and overtime and clock<=180
    limit=1250 if chain else 650
    if not near_time and not any(0<int(h)<=limit for h in w[182:185]):return None
    own=min((int(h) for h in w[179:182] if h),default=0)
    opponent=min((int(h) for h in w[182:185] if h),default=0)
    best=None
    for j in (2,0,1):
        life=int(w[182+j])
        if life<=0 or (life>limit and not near_time):continue
        if j!=2 and not overtime and remaining>145:continue
        inflight=max(0.,1000.*(_feature(w,43+j,54) if j!=2 else _feature(w,0,44)))
        if inflight>=life-1:continue
        # Do not give up tempo in regulation with our current attack
        # already projected to secure a crown.
        if not overtime and 2000.*_feature(w,43+j,51)>=life-1:continue
        v=int(w[195+j])
        cx,cy=(v&65535)*.001,(v>>16)*.001
        if not (0<=cx<=18 and 16<=cy<=32):continue
        offers=[]
        for k in range(4):
            if not (spell>>k)&1 or not legal[k]:continue
            cf=e[k].view(np.int8).reshape(576,16)
            ids=np.flatnonzero(cells[k]&(cf[:,2]>0))
            if not len(ids):continue
            d2=(ids%18+.5-cx)**2+(ids//18+.5-cy)**2
            ids=ids[d2<=2.26]
            if j!=2:ids=ids[cf[ids,3]==0]
            if not len(ids):continue
            damage=cf[ids,2].astype(np.float32)*(500./32.)
            ids=ids[damage>=min(life-7.8125,float(damage.max()))]
            score=tile[k,ids]-.035*cf[ids,12]
            loc=int(ids[score.argmax()])
            dmg=float(cf[loc,2])*(500./32.)
            eta=round(int(cf[loc,12])*90./32.)
            if eta>clock+2:continue
            cost=round(10.*_feature(w,k+1,0))
            offers.append((k,loc,dmg,eta,cost))
        for k,loc,dmg,eta,cost in offers:
            solo=dmg+7.8125>=life
            follow=mode>=2 and inflight>0 and dmg+inflight>=life+5
            # A two-spell plan must be affordable now. Reconsider the second
            # command on the next public observation, never cache a script.
            two=chain and overtime and any(other!=k and dmg+more>=life+16 and
                    (cost+extra)*10000<=int(w[186]) and max(eta,delay+20)<clock
                    for other,_,more,delay,extra in offers)
            tie=near_time and j!=2 and own<=opponent and life==opponent and life-dmg+8<own
            if not (solo or follow or two or tie):continue
            priority=(j==2,solo,follow,two,-eta if solo else eta,-cost,float(tile[k,loc]),-k)
            if best is None or priority>best[0]:best=(priority,k+1,loc)
    return None if best is None else best[1:]

def _rank_spells(tile,cf,weight):
    # Public projected splash, kills, crown damage, wake risk and overlap.
    v=cf.view(np.int8).reshape(576,16).astype(np.float32)/32
    gain=.6*v[:,0]+.8*v[:,1]+1.8*v[:,2]-2.5*v[:,3]+.4*v[:,10]-.5*v[:,11]
    return tile+weight*gain

def choose(w,e,act,tile,legal,cells,state,settings,rng=None):
    state,seed=_split(state)
    flags=int(w[176])
    if settings.finish:
        special=_finish(w,e,tile,legal,cells,settings.finish)
        if special is not None:return special[0],special[1],state
    if rng is None:rng=torch.Generator(device='cpu')
    rng.manual_seed(seed)
    z=gate_logits(act,legal,flags,int(w[186]),settings)
    z[1:].masked_fill_(~torch.from_numpy(legal),-torch.inf)
    slot=int(torch.multinomial(z.softmax(0),1,generator=rng).item())
    card=1<=slot<=4
    k=slot-1 if card else 0
    is_spell=bool(flags&(4096<<k))
    temp=settings.s if is_spell else settings.t
    scores=tile[k]
    if card and is_spell and settings.rank:
        scores=_rank_spells(scores,e[k],settings.rank)
    t=torch.from_numpy(np.array(scores,dtype=np.float32,copy=True))
    if not card:t.fill_(-torch.inf);t[0]=0.
    else:t.masked_fill_(~torch.from_numpy(cells[k]),-torch.inf)
    pos=int(torch.multinomial((t/temp).softmax(0),1,generator=rng).item())
    if (slot and not legal[slot-1]) or (card and not cells[k,pos]):
        raise RuntimeError('Rejected non-legal action')
    return slot,pos if card else 0,state

@torch.inference_mode()
def sample_action(actor,words,effects,rng_state,settings):
    """Drop-in sampler for the unmodified release actor. Return slot, tile, next RNG."""
    legal,cells=_public(words,effects)
    z,t=actor.forward_batch(words[None],effects[None])
    return choose(words,effects,z[0],t[0],legal,cells,rng_state,settings)
