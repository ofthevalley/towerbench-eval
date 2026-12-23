"""Entity V2 的有向关系与公开对手信息。距离单位为格，时间单位为秒。"""
import torch
from torch import nn

from ..env.tables import STAT_COLS
from ..env.combat import C, FLAGS, OVERRIDES, STAT_INDICES, CORE, CORE_FLAGS, CORE_INDICES, N_CORE, N_COMBAT

IDX = {k: i for i, k in enumerate(STAT_COLS)}
RELATIONS = (
    "known", "enemy", "can_ij", "can_ji", "mutual", "building_j", "tower_j", "air_j",
    "center_margin", "edge_margin", "reverse_margin", "near_ij", "near_ji", "edge_distance",
    "closing", "distance_half", "distance_one", "eta", "approaching", "deploy_i", "deploy_j",
    "collision_i", "collision_j", "near_after_one",
)


COMBAT_RELATIONS = (
    "in_range", "threat_now", "threat_in_one", "tower_now", "tower_after_cast",
    "target_invisible", "source_disarmed", "target_reduction", "target_deflects",
    "taunt_zone", "taunted", "windup", "first_shot", "phase_left", "too_close",
    "splash_zone", "in_aura", "in_dash_range", "siege", "tower_multiplier",
    "in_tether", "in_charge_zone", "spawn_trigger", "strong_hit", "line_reach",
    "ice_marked_target", "target_frozen", "blast_zone", "blast_at_deploy",
)


class CombatExtension(nn.Module):
    """Residual projections are appended after V2 parameters for optimizer migration.

    Existing unit/interaction paths see corrected stats immediately. Only the new
    descriptors (timers, threat windows, etc.) need learned projections.
    """

    def __init__(self, dim, heads, layers, *, compact=False):
        super().__init__()
        self.compact = compact
        flags = CORE_FLAGS if compact else FLAGS
        if compact:
            self.register_buffer('columns', torch.tensor(CORE_INDICES, dtype=torch.long), persistent=False)
        self.register_buffer('indices', torch.tensor(STAT_INDICES, dtype=torch.long), persistent=False)
        scales = {k: 10. for k in ('left', 'cast_age', 'taunt_radius', 'projectile_range', 'aura_radius',
                                   'dash_range', 'charge_radius', 'spawn_trigger', 'strong_range', 'blast_radius')}
        scales.update(windup=5., first_shot=5., deploy_s=5., tether_dx=18., tether_dy=32.)
        self.register_buffer('scales', torch.tensor([scales.get(k, 1.) for k in flags]), persistent=False)
        self.unit = nn.Linear(len(flags), dim, bias=False)
        self.pair = None if compact else nn.Linear(len(COMBAT_RELATIONS), heads * layers, bias=False)
        self.reset_output()

    def reset_output(self):
        nn.init.zeros_(self.unit.weight)
        if self.pair is not None:
            nn.init.zeros_(self.pair.weight)

    def prepare(self, rows):
        if self.compact and rows.shape[-1] == N_COMBAT:
            # An arena with a full-width opponent uses a shared observation.
            rows = rows.index_select(-1, self.columns)
        if rows.shape[-1] != (N_CORE if self.compact else N_COMBAT):
            raise ValueError('Combat observation layout does not match model')
        if hasattr(self, 'reference_enabled'):
            rows = torch.where(self.reference_enabled, rows, 0.)
        return rows

    def descriptors(self, combat):
        return self.unit(combat[..., len(OVERRIDES):].to(self.scales.dtype) / self.scales)

    def effective(self, base, combat):
        # A zero-filled legacy BC row is *unknown*, not a zero range or a stun.
        new = combat[..., :len(OVERRIDES)].to(base.dtype)
        merged = base.index_copy(-1, self.indices, new)
        return torch.where(combat[..., C['present']:C['present'] + 1] > .5, merged, base)


def relations(num, stats, combat=None, *, include_extra=False, base_stats=None, king_active=None,
              reach_only=False, reference_enabled=None):
    """[B,N,18], [B,N,S] -> [B,N,N,F]。行 i 看列 j。只对兵、建筑和塔估算交战。
    stats 已包含当帧的动态攻击模式。外推给出几何威胁，不读取引擎锁定目标。
    """
    compact = combat is not None and combat.shape[-1] == N_CORE
    fields = CORE if compact else C
    if reach_only and (include_extra or combat is None):
        raise ValueError('Reach labels require combat rows only')
    if include_extra and compact:
        raise ValueError('Compact policies use the 24 V2 relations only')
    if include_extra and combat is None:
        raise ValueError('extra combat relations require ent_combat')
    u, s = num.float(), stats.float()
    actors = (u[..., 0] > 0) & (u[..., 11:15].sum(-1) > 0)
    valid = actors[:, :, None] & actors[:, None, :]
    valid = valid & ~torch.eye(u.shape[1], dtype=torch.bool, device=u.device)[None]
    visible = actors
    if combat is not None and not compact:
        visible = actors | ((u[..., 0] > 0) & (combat[..., C["blast_radius"]] > 0))
    u = u.masked_fill(~visible[..., None], 0)
    s = s.masked_fill(~actors[..., None], 0)

    def src(x):
        return x[:, :, None]

    def dst(x):
        return x[:, None, :]

    def col(k):
        return s[..., IDX[k]]

    air = u[..., 9] > .5
    team = u[..., 10] > .5
    tower = (u[..., 13] + u[..., 14]) > .5
    building = (u[..., 12] > .5) | tower
    known = col("known") > .5
    pair_known = src(known) & dst(known)
    enemy = src(team) != dst(team)
    hits = torch.where(dst(air), src(col("hits_air")), src(col("hits_ground"))) > .5
    can = enemy & pair_known & hits & (~src(col("only_buildings") > .5) | dst(building))

    # rasterize.entities: normalized x,y; vx,vy in world units/tick / 100, 20 ticks/s.
    dx = (dst(u[..., 1]) - src(u[..., 1])) * 18
    dy = (dst(u[..., 2]) - src(u[..., 2])) * 32
    vx = (dst(u[..., 3]) - src(u[..., 3])) * 2
    vy = (dst(u[..., 4]) - src(u[..., 4])) * 2

    def distance(t):
        return ((dx + vx * t).square() + (dy + vy * t).square() + 1e-6).sqrt()

    d = distance(0)
    if not reach_only:
        d1 = distance(1)
        closing = -(dx * vx + dy * vy) / d
    r = col("collision") * 1.5
    radii = src(r) + dst(r)
    edge = (d - radii).clamp_min(0)
    reach = src(col("range") * 9)
    margin = reach - edge
    if not reach_only:
        margin1 = reach + radii - d1
    can1 = can
    if combat is not None:
        c = combat.float().masked_fill(~(combat[..., C['present']] > .5).unsqueeze(-1), 0)

        def attr(key):
            return c[..., fields[key]]

        min_range = src(attr("min_range"))
        inside = min_range > 0
        margin = torch.where(inside, torch.minimum(margin, edge - min_range), margin)
        invisible = dst(attr("invisible") > .5)
        can = can & ~dst(attr("untargetable") > .5) & ~invisible & ~(src(attr("troops_only") > .5) & dst(building))
        disarmed = attr("disarmed") > .5
        if king_active is not None:
            awake = torch.where(team, king_active[:, 1:2], king_active[:, :1]) > .5
            if reference_enabled is not None:
                awake = awake | ~reference_enabled
            disarmed = disarmed | ((u[..., 14] > .5) & ~awake)
        compatible = can & ~src(disarmed)
        ready_in = src(torch.maximum(attr("deploy_s"), attr("windup")))
        can = compatible & (ready_in <= 0)
        can1 = compatible & (ready_in <= 1.)
        # If siege expires before the forecast, use the normal attack distance.
        if reach_only:
            return valid & pair_known & enemy, can & (margin >= -.02) & valid
        if base_stats is not None:
            expires = src((attr('siege') > .5) & (attr('clock') > .5) & (attr('left') <= 1.))
            margin1 = torch.where(expires, src(base_stats[..., IDX['range']].float() * 9) + radii - d1, margin1)
        margin1 = torch.where(inside, torch.minimum(margin1, d1 - radii - min_range), margin1)
    reverse = can.transpose(1, 2)
    near = torch.sigmoid(margin / .35) * can
    eta = (-margin).clamp_min(0) / closing.clamp_min(.1)
    eta = torch.where((margin < 0) & (closing <= 0), 5., eta).clamp_max(5.)
    if combat is not None:
        escaping = (edge < min_range) & inside
        escape_eta = torch.where(closing < 0, (min_range - edge) / (-closing).clamp_min(.1), 5.)
        eta = torch.where(escaping, escape_eta, eta)
        adjusted = torch.where(compatible, torch.maximum(eta, ready_in), 5.).clamp_max(5.)
        # Legacy V2 also retained the geometric ETA on incompatible pairs.
        eta = adjusted if reference_enabled is None else torch.where(reference_enabled, adjusted, eta)
    f = [
        pair_known, enemy, can, reverse, can & reverse, dst(building), dst(tower), dst(air),
        (reach - d) / 8, margin / 8, margin.transpose(1, 2) / 8, near, near.transpose(1, 2), edge / 16,
        closing.clamp(-8, 8) / 4, distance(.5) / 16, d1 / 16, eta / 5, closing > 0,
        src(u[..., 7]), dst(u[..., 7]), src(r), dst(r), torch.sigmoid(margin1 / .35) * can1,
    ]
    features = torch.stack([x.expand_as(d) for x in f], -1)
    if not include_extra:
        return features, valid
    # Hard reach uses continuous coordinates. Allow a small error from float16
    # normalization of coordinates at a tile boundary.
    in_range = compatible & (margin >= -.02)
    now = in_range & can
    tower_pair = enemy & dst(tower)
    siege = src(attr("siege") > .5)
    upcoming = in_range & (ready_in > 0)
    tx, ty = src(attr("tether_dx")), src(attr("tether_dy"))
    projection = ((dx * tx + dy * ty) / (tx.square() + ty.square()).clamp_min(1e-6)).clamp(0, 1)
    beam_d2 = (dx - projection * tx).square() + (dy - projection * ty).square()
    width = src(attr("tether_width"))
    blast = src(attr("blast_radius"))
    blast_radius = blast + dst(r)
    bomb_target = enemy & (blast > 0) & dst(actors)
    extra = [
        in_range, now, can1 & (margin1 >= -.02), tower_pair & now, tower_pair & upcoming,
        invisible, src(disarmed), dst(attr("reduction")),
        enemy & (dst(attr("reflect")) > .5) & (src(attr("deflectable")) > .5),
        enemy & (src(attr("taunt_radius")) > 0) & (edge <= src(attr("taunt_radius"))),
        src(attr("taunted")), ready_in / 5, src(attr("first_shot")) / 5, src(attr("left")) / 10,
        inside & (edge < min_range), (src(col("splash")) > 0) & (edge <= src(col("splash") * 3)),
        enemy & (src(attr("aura_radius")) > 0) & (edge <= src(attr("aura_radius"))),
        enemy & (src(attr("dash_range")) > 0) & (edge <= src(attr("dash_range"))),
        siege, (tower_pair & compatible) * (1 + src(col("tower_dmg"))),
        enemy & (width > 0) & (beam_d2 <= (width * .5 + dst(r)).square()),
        enemy & ~dst(building) & (src(attr("charge_radius")) > 0) & (edge <= src(attr("charge_radius"))),
        enemy & (src(attr("spawn_trigger")) > 0) & (edge <= src(attr("spawn_trigger"))),
        now * (edge <= src(attr("strong_range"))) * src(attr("strong_multiplier")),
        compatible & (src(attr("projectile_range")) > 0) & (edge <= src(attr("projectile_range"))),
        enemy & src(attr("ice_caster") > .5) & dst(attr("ice_mark") > .5) & ~invisible,
        dst(attr("frozen")), bomb_target & (d <= blast_radius),
        bomb_target & (distance(src(attr("deploy_s"))) <= blast_radius),
    ]
    return features, valid, torch.stack([x.expand_as(d) for x in extra], -1)


class InteractionBias(nn.Module):
    def __init__(self, heads, layers, hidden=32):
        super().__init__()
        self.layers, self.heads = layers, heads
        self.mlp = nn.Sequential(nn.Linear(len(RELATIONS), hidden), nn.SiLU(), nn.Linear(hidden, layers * heads))
        self.reset_output()

    def reset_output(self):
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, num, stats, dtype, combat=None, extension=None, base_stats=None, king_active=None):
        if combat is None or extension.pair is None:
            features, valid = relations(num, stats, combat, base_stats=base_stats, king_active=king_active,
                                        reference_enabled=getattr(extension, 'reference_enabled', None))
            extra = None
        else:
            features, valid, extra = relations(num, stats, combat, include_extra=True, base_stats=base_stats,
                                               king_active=king_active)
        y = self.mlp(features.to(dtype))
        b, n = num.shape[:2]
        y = y.masked_fill_(~valid[..., None], 0)
        if extra is not None:
            # A delayed explosion has no HP and is never an attackable actor.
            # Only the residual may describe its zone, without a fake static edge.
            blast = extra[..., -2:].bool().any(-1)
            y = y + extension.pair(extra.to(dtype)).masked_fill(~(valid | blast)[..., None], 0)
        return y.view(b, n, n, self.layers, self.heads).permute(0, 3, 4, 1, 2)


class OpponentEncoder(nn.Module):
    """对已公开的牌做注意力池化，再残差注入 LSTM 输入。无已知牌时恒为零。"""
    def __init__(self, dim, hidden):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.proj = nn.Linear(dim, hidden, bias=False)
        self.reset_output()

    def reset_output(self):
        nn.init.zeros_(self.proj.weight)

    def forward(self, tokens, valid):
        tokens = tokens.masked_fill(~valid[..., None], 0)
        z = self.score(tokens).squeeze(-1).float().masked_fill(~valid, -1e9)
        weights = z.softmax(-1) * valid
        return self.proj((weights.to(tokens.dtype)[..., None] * tokens).sum(1))
