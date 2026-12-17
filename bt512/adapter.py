from arena.kata_v2_adapter import _masks
from arena.bt_ruler import CardAction
from operator import index
class Seat:
    def __init__(self,cid,bot):
        self.agent_id,self.bot=cid,bot
    def reset(self,*,side,deck,seed,match_meta):
        self.bot.reset(side=side,deck=tuple(deck),seed=seed)
    def close(self):
        if hasattr(self.bot,'close'):self.bot.close()
    def act_obs_v4_public(self,words,effects,tick,names):
        legal,tiles=_masks(words,effects,tick,names,(60,1))
        move=self.bot.act(words,effects,tick,names,legal.copy(),tiles.copy())
        if move is None:return 0,0,None
        i,t=map(index,move)
        if i not in range(6) or not legal[i]:raise ValueError('illegal option')
        if i>=4:
            if t!=0:raise ValueError('ability expects tile 0')
            return i+1,0,CardAction(tick=int(tick),card='',tile_x=0,tile_y=0,kind='ability',ability_target_id=i-4)
        if t not in range(576) or not tiles[i,t]:raise ValueError('illegal tile')
        return i+1,t,CardAction(tick=int(tick),card=names[i],tile_x=t%18,tile_y=t//18,kind='play',hand_slot=i)
