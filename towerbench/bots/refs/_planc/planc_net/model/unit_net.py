"""cr_ai/model/unit_net.py — 以单位为主干的网络（model.arch = unit | entity，2026-12-05）。

Net(cfg) 按 model.arch 自动建这里的 UnitNet；对外接口（encode / forward / place_logits / value_from……）、观测字段、存档格式
都和 net.py 的原结构（arch = grid）一样，训练、推理、评测的代码不用区分。现成的叠加配置：configs/arch_unit.yaml。

为什么另起一个结构（2026-12-04 的诊断，runs/scratch/arch_1204）：原结构里单位信息主要靠实体分支进来，但那一路不用坐标
（把坐标抹成常数后和原版对打 0.514 ± 0.013），几何全靠 16×9 上的 8 个卷积块（每步计算的 87%），而场上平均只有 11.6 个单位；
各个头读到的向量里几乎没有位置信息；网络也看不到单位打多疼、多远、多快（只能靠嵌入去背）。

结构：
  词元 = 1 个全局 + 5 张手牌 + K 个技能 + 8 张对手见过的牌 ｜ 2 个待执行的出牌 + 上一个动作 + N 个单位（竖线后面的有坐标）
    单位：编号嵌入 + 单位列表的 18 个数值 + 按编号查的数值表（tables.unit_stats：伤害、攻速、射程、移速……）→ MLP
    牌：  卡牌 / 形态嵌入 + 各自的数值 + 按编号查的牌面数值表（tables.card_stats）→ MLP
    全局：标量、塔状态、自己的卡组（每张过 MLP 再 mean + max 池化）→ MLP
    坐标：x、y 的正余弦编码 → 线性层，加到有坐标的词元上
  → unit_layers 层 Transformer（pre-LN）；有坐标的词元两两之间按相对位置（差多少格、多远）加注意力偏置（model.unit_rel）
  → 融合 [全局词元; 我方单位平均; 敌方单位平均; 全体单位最大; 5 张手牌] → LSTM → h
  牌头：手牌 / 技能 score = MLP([h; 这张牌的词元输出])（牌的词元在主干里已经看过场上的单位），不出 = MLP(h)；价值头同原结构
  位置头（只在出了手牌的行上算），两种：
    arch = unit    有坐标的词元各自投影后按所在格子加到 32×18 网格上，拼上格子本身的属性（法术覆盖范围、河道、可下兵区域、塔占位），
                   用 [h; 选中的牌] 做 FiLM，过 unit_place_blocks 个残差块 → 576 个 logit
    arch = entity  576 个格子各一个查询向量（格子的位置编码 + [h; 选中的牌]），对全部词元做 unit_place_layers 层交叉注意力
                   （同样带相对位置偏置）→ 576 个 logit；全程没有卷积，也不读网格观测

单位列表的宽度：有效单位都排在前面、后面是补齐的空行。平时按这一批里最靠后的有效单位截短（省一半以上的计算和显存）；
正在录 CUDA Graph 时不截——录下来的图形状是定死的，不能跟着数据变，要省就由调用方给短的（ppo.rollout_entity_bucket）。
补齐的空行不参与注意力和池化，截不截结果一样。

数值表是固定的缓冲区、不是学出来的：建网时按配置对应的数据表算好，跟着存档走（采样进程、实战端加载存档就拿到同一份，
不依赖本机的数据表）。换了平衡版本要显式刷新：refresh_stats(net, cfg)。

扩展观测（model.obs_ext）同原结构：每一路是权重从 0 开始的线性层（ext_*），加到对应词元上；BC 数据里这些输入全是 0，
权重留在 0，之后在模拟器里学。
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env import tables
from ..env.features import AB_EXT, FORM_EXT, N_HAND, N_SCAL, N_STATUS
from ..env.rasterize import F_SPELL_OWN, N_ENT_F, N_FLOAT
from .net import GH, GW, N_FORMS, N_TSTATE, NCELL, Net, _mlp, input_keys

N_FREQ = 7                          # 坐标正余弦编码的频率数：周期从整个场地到约半格（x）/ 一格（y）
N_POS = 2 + 4 * N_FREQ
N_PAIR = 8                          # 相对位置特征的个数（见 PairBias）
TRIM_STEP = 8                       # 训练时单位列表截到这个数的整数倍
PLACE_STEP = 32                     # 位置头只算出牌行时（forward），卷积解码头的行数补到这个数的整数倍
N_STATIC = N_FLOAT - F_SPELL_OWN    # 网格观测最后 4 个通道：法术归属、河道 / 桥、己方可下兵区域、塔占位
ENT_TEAM = 10                       # ent_num 里「是不是敌方」那一列（env/rasterize.py: entities）
D_UID = 48                          # 单位编号嵌入的宽度
T_GLOB, T_HAND, T_AB, T_OPP, T_PEND, T_LAST, T_UNIT = range(7)


def fourier(xy):
    """[..., 2]（x、y 都归一化到 0–1）→ [..., N_POS]：原值 + 各频率的正余弦。在 float32 里算（半精度下高频的相位不够准）。"""
    xy = xy.float()
    f = xy.unsqueeze(-1) * (math.pi * 2.0 ** torch.arange(N_FREQ, device=xy.device, dtype=torch.float32))
    return torch.cat([xy, f.sin().flatten(-2), f.cos().flatten(-2)], -1)


def _policy_stats(logic, dynamic):
    if dynamic:
        from ..env.combat import stat_tables
        return stat_tables(logic)
    return tables.unit_stats(logic), tables.card_stats(logic)


def stat_logic(cfg):
    """数值表读哪个数据表目录：配置对应的引擎版本的那一份；这台机器上没有那个引擎快照（只做 BC、实战端）时用当前的 tables.LOGIC。"""
    try:
        p = os.fspath(tables.logic_dir_for(cfg))
    except (OSError, ValueError, KeyError):
        return tables.LOGIC
    return p if os.path.isdir(p) else tables.LOGIC


def _trim_width(num):
    """这一批里最靠后的有效单位排在第几行 → 向上取到 TRIM_STEP 的整数倍（至少 TRIM_STEP、不超过原宽度）。"""
    rows = (num[..., 0] > 0).any(0).nonzero()
    last = int(rows.max()) + 1 if rows.numel() else 1
    return min(num.shape[1], max(TRIM_STEP, -(-last // TRIM_STEP) * TRIM_STEP))


class PairBias(nn.Module):
    """两组坐标两两之间的相对位置 → 每层、每个注意力头一个偏置。最后一层从 0 开始（一开始 = 不加偏置）。"""

    def __init__(self, heads, layers, hidden=32):
        super().__init__()
        self.heads, self.layers = heads, layers
        self.mlp = nn.Sequential(nn.Linear(N_PAIR, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, layers * heads))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, q, k, dt):
        """q [B, Q, 2]、k [B, K, 2]（归一化坐标）→ [B, 层, 头, Q, K]。特征以格为单位：横 / 纵向差、距离，以及几个不同尺度的「离得近」。"""
        q, k = q.float(), k.float()
        dx = (q[:, :, None, 0] - k[:, None, :, 0]) * GW
        dy = (q[:, :, None, 1] - k[:, None, :, 1]) * GH
        r = torch.sqrt(dx * dx + dy * dy + 1e-4)
        f = torch.stack([dx / 16, dy / 16, r / 16, dx.abs() / 16, dy.abs() / 16, torch.exp(-r / 1.5), torch.exp(-r / 4.0), torch.exp(-r / 10.0)], -1)
        B, Q, K = dx.shape
        return self.mlp(f.to(dt)).view(B, Q, K, self.layers, self.heads).permute(0, 3, 4, 1, 2)


class UBlock(nn.Module):
    """主干的一层（pre-LN 自注意力 + 前馈）。手写注意力，理由同 net.py 的 EntBlock：要能录进 CUDA Graph。"""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.ReLU(inplace=True), nn.Linear(ff * d, d))

    def forward(self, x, mask):
        """x [B, T, d]；mask：加在注意力分数上的偏置，[B, 1, 1, T]（只屏蔽空词元，−inf）或 [B, 头, T, T]（再加相对位置偏置）。"""
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype))
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


class XBlock(nn.Module):
    """落点查询对词元的一层交叉注意力 + 前馈（arch = entity 的位置头）。查询之间互不相看：每个格子各自去读场上的单位。"""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.ReLU(inplace=True), nn.Linear(ff * d, d))

    def forward(self, x, mem, mask):
        """x [B, Q, d]（查询）；mem [B, T, d]（词元）；mask [B, 1, 1, T] 或 [B, 头, Q, T]。"""
        B, Q, D = x.shape
        T = mem.shape[1]
        q = self.q(self.n1(x)).view(B, Q, self.h, D // self.h).transpose(1, 2)
        k, v = self.kv(mem).view(B, T, 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype))
        x = x + self.proj(y.transpose(1, 2).reshape(B, Q, D))
        return x + self.ff(self.n2(x))


class GNBlock(nn.Module):
    """32×18 上的残差块（arch = unit 的位置头）。用 GroupNorm 不用 BatchNorm：位置头只在出了手牌的行上算，一批几行不一定，靠不了批统计。"""

    def __init__(self, c, groups=8):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n1 = nn.GroupNorm(groups, c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(groups, c)

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)), inplace=True)
        return F.relu(x + self.n2(self.c2(y)), inplace=True)


class UnitNet(Net):
    def __init__(self, cfg, state_dict):
        nn.Module.__init__(self)                                  # 不走 Net.__init__（那是原结构的主干）；共用的头用 Net._build_*
        mc = cfg.model
        self.arch = str(mc.arch)
        if self.arch not in ('unit', 'entity'):
            raise ValueError('model.arch 只能是 grid / unit / entity（现在 %r）' % self.arch)
        if not mc.get('entity', False):
            raise ValueError('model.arch = %s 要读单位列表：同时打开 model.entity（见 configs/arch_unit.yaml）' % self.arch)
        for k in ('spatial_card_dim', 'joint_moves', 'ice_timing'):
            if mc.get(k):
                raise ValueError('model.%s 只有原结构（model.arch = grid）支持' % k)
        self.K = cfg.env.max_abilities
        self.entity = True
        H = int(mc.hidden)
        d, L, heads, ff = int(mc.get('unit_dim', 256)), int(mc.get('unit_layers', 6)), int(mc.get('unit_heads', 8)), int(mc.get('unit_ff', 4))
        nu, nc = state_dict["ent_uid.weight"].shape[0], state_dict["card_emb.weight"].shape[0]
        self.input_keys = input_keys(cfg)
        self.card_emb = nn.Embedding(nc, 32)
        self.form_emb = nn.Embedding(N_FORMS, 8)
        self.ent_uid = nn.Embedding(nu, D_UID)
        ce = 32 + 8                                               # 卡牌嵌入 + 形态嵌入（同原结构；特权价值头也按这个宽度读牌）
        # 数值表：固定的缓冲区，跟着存档走（见文件头）
        self.use_stats = bool(mc.get('unit_stats', True))
        su = sc = 0
        if self.use_stats:
            self.stat_source = "checkpoint"
            us, cs = (state_dict[k].detach().cpu().contiguous().numpy().copy() for k in ("unit_stats", "card_stats"))
            if not us[:, 0].any() or not cs[:, tables.N_STAT].any():
                raise ValueError('数值表是空的：数据表目录 %s 里没有读到单位 / 卡牌' % self.stat_source)
            self.register_buffer('unit_stats', torch.from_numpy(us))
            self.register_buffer('card_stats', torch.from_numpy(cs))
            if cfg.paths.get('refresh_policy_stats'):
                # Keep the calibrated CPU originals outside the state dict. History
                # slots may load either a static V2 opponent or a dynamic policy.
                self.balance_tables = {
                    dynamic: tuple(torch.tensor(a) for a in _policy_stats(self.stat_source, dynamic))
                    for dynamic in (False, True)
                }
            su, sc = us.shape[1], cs.shape[1]
        cc = ce + sc
        # 各类词元的输入
        self.hand_slot = mc.get('hand_slot', 'onehot')           # 同原结构：onehot = 5 维槽位；next = 只标「是不是下一张」
        self.unit_in = _mlp(D_UID + N_ENT_F + su, d, d, act_out=False)
        self.hand_in = _mlp(cc + 3 + (N_HAND if self.hand_slot == 'onehot' else 1), d, d, act_out=False)
        self.ab_in = _mlp(cc + 2, d, d, act_out=False)
        self.opp_in = _mlp(cc + 3, d, d, act_out=False)
        self.pend_in = _mlp(cc + 1, d, d, act_out=False)         # 牌 + 距执行的时间；落点走坐标编码
        self.last_in = _mlp(cc, d, d, act_out=False)
        self.deck_mlp = _mlp(cc, 64, 64)
        self.glob_in = _mlp(N_SCAL + N_TSTATE + 128, d, d, act_out=False)
        self.pos_in = nn.Linear(N_POS, d)
        self.tok_type = nn.Parameter(torch.randn(7, d) * 0.02)   # 词元类别：全局 / 手牌 / 技能 / 对手的牌 / 待执行 / 上一个动作 / 单位
        # 主干
        self.rel = PairBias(heads, L) if mc.get('unit_rel', True) else None
        self.blocks = nn.ModuleList([UBlock(d, heads, ff) for _ in range(L)])
        self.out_norm = nn.LayerNorm(d)
        ln = bool(mc.get('ln', False))
        hh = int(mc.get('head_hidden', 128))
        self.fuse = nn.Sequential(nn.Linear((4 + N_HAND) * d, H), *([nn.LayerNorm(H)] if ln else []), nn.ReLU(inplace=True))
        self.lstm = nn.LSTMCell(H, H)
        # 头
        self.noop_head = _mlp(H, hh, 1, act_out=False, ln=ln)
        self.card_score = _mlp(H + d, hh, 1, act_out=False, ln=ln)
        if self.arch == 'unit':
            C, nb = int(mc.get('unit_place_channels', 96)), int(mc.get('unit_place_blocks', 4))
            self.place_c = C
            self.place_tok = nn.Linear(d, C)
            self.place_stem = nn.Sequential(nn.Conv2d(C + N_STATIC, C, 3, padding=1, bias=False), nn.GroupNorm(8, C))
            self.place_pos = nn.Parameter(torch.zeros(1, C, GH, GW))                       # 每个格子一个可学的偏置（卷积本身不知道自己在场地的哪儿）
            self.film = nn.ModuleList([nn.Linear(H + d, 2 * C) for _ in range(2)])        # 进残差块之前、过了一半之后各调制一次
            self.place_res = nn.ModuleList([GNBlock(C) for _ in range(nb)])
            self.place_conv = nn.Sequential(nn.Conv2d(C, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 1, 1))
            for m in self.film:                                                            # 从 0 开始 = 一开始不调制（同原结构）
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        else:
            dq, lq = int(mc.get('unit_place_dim', 128)), int(mc.get('unit_place_layers', 2))
            cy, cx = torch.meshgrid(torch.arange(GH), torch.arange(GW), indexing='ij')
            xy = torch.stack([(cx.flatten() + 0.5) / GW, (cy.flatten() + 0.5) / GH], -1)   # 格子中心（和 features.cell_xy 同一套归一化）
            self.register_buffer('cell_xy', xy, persistent=False)
            self.register_buffer('cell_ff', fourier(xy), persistent=False)
            self.pq_mem = nn.Linear(d, dq)
            self.pq_cell = nn.Parameter(torch.randn(NCELL, dq) * 0.02)
            self.pq_pos = nn.Linear(N_POS, dq)
            self.pq_cond = nn.Linear(H + d, dq)
            self.pq_rel = PairBias(4, lq) if mc.get('unit_rel', True) else None
            self.pq_blocks = nn.ModuleList([XBlock(dq, 4, 2) for _ in range(lq)])
            self.pq_norm = nn.LayerNorm(dq)
            self.pq_out = nn.Linear(dq, 1)
        self._build_value(cfg, H, hh, ln, ce)
        self.H = H
        self.d = d
        # 扩展观测：权重从 0 开始的线性层，加到对应词元上（名字沿用原结构的 ext_*：存档里没有也能加载，见 net.py: load_weights）
        self.obs_ext = bool(mc.get('obs_ext', False))
        if self.obs_ext:
            self.ext_ab = nn.Linear(AB_EXT, d, bias=False)
            self.ext_hand = nn.Linear(FORM_EXT, d, bias=False)
            self.ext_opp = nn.Linear(FORM_EXT, d, bias=False)
            self.ext_ent = nn.Linear(N_STATUS, d, bias=False)
            for m in (self.ext_ab, self.ext_hand, self.ext_opp, self.ext_ent):
                nn.init.zeros_(m.weight)
        self.spatial_card = self.joint_move = self.ice_timing = None
        self.ent_trim = None                                      # 单位列表截不截：None = 不在录 CUDA Graph 就截（见文件头）；True / False = 强制
        self._build_aux(mc, H, hh, ln, nc)
        # 保持 V1 主优化器参数顺序。新分支只改残差，旧快照加载时输出清零。
        from .interaction import CombatExtension, InteractionBias, OpponentEncoder
        self.interaction = self.opp_cycle_proj = self.opp_encoder = None
        if mc.get('interaction_bias'):
            if not self.use_stats:
                raise ValueError('interaction_bias requires model.unit_stats')
            self.interaction = InteractionBias(heads, L, int(mc.get('interaction_hidden', 32)))
        if mc.get('opp_cycle'):
            self.opp_cycle_proj = nn.Linear(5, d, bias=False)
            nn.init.zeros_(self.opp_cycle_proj.weight)
        if mc.get('opp_encoder'):
            self.opp_encoder = OpponentEncoder(d, H)
        self.combat = (CombatExtension(d, heads, L, compact=bool(mc.get('compact_combat')))
                       if mc.get('dynamic_combat') else None)
        if mc.get('aux_combat'):
            from .combat_aux import CombatAux
            self.aux_combat = CombatAux(dq, H, self.K, cfg.env.frame_skip)
            if mc.get('aux_flight'):
                from .flight_aux import FlightAux
                self.aux_flight = FlightAux(dq, H, self.aux_combat.offset)

    # ---------------- 编码 ----------------
    def _cardf(self, ids, forms, dt):
        ids = ids.long()
        parts = [self.card_emb(ids), self.form_emb(forms.long())]
        if self.use_stats:
            parts.append(self.card_stats[ids].to(dt))
        return torch.cat(parts, -1)

    def encode(self, o):
        """→ (融合特征 [B, H], 位置头用的两个张量, 手牌的词元输出 [B, 5, d], 技能的词元输出 [B, K, d])。
        位置头用的两个张量沿用原结构的名字 f16 / skip（调用方只是按行挑出来再传回 place_logits，不看内容）：
          arch = unit    f16 = 词元散射出的网格 [B, C, 32, 18]；skip = 格子本身的属性 [B, 4, 32, 18]
          arch = entity  f16 = 词元 [B, T, dq]；skip = 每个词元的 [有效, 有坐标, x, y] [B, T, 4]"""
        dt = self.card_emb.weight.dtype                           # 推理时整网可转半精度（采样进程），输入跟着转
        eid, num = o['ent_id'], o['ent_num']
        X = self.obs_ext
        est = o['ent_ext'] if X else None
        if not (eid.is_cuda and torch.cuda.is_current_stream_capturing()) if self.ent_trim is None else self.ent_trim:
            n = _trim_width(num)
            eid, num = eid[:, :n], num[:, :n]
            est = est[:, :n] if X else None
        B, N = eid.shape[:2]
        K = self.K
        dev = eid.device
        # 单位
        combat = self.combat.prepare(o['ent_combat'][:, :N]) if self.combat is not None else None
        uvalid = num[..., 0] > 0
        uid = eid[..., 0].long()
        parts = [self.ent_uid(uid), num.to(dt)]
        if self.use_stats:
            base_stats = self.unit_stats[uid]
            unit_stats = self.combat.effective(base_stats, combat) if combat is not None else base_stats
            parts.append(unit_stats.to(dt))
        u = self.unit_in(torch.cat(parts, -1))
        if combat is not None:
            u = u + self.combat.descriptors(combat)
        # 牌
        if self.hand_slot == 'onehot':
            slot = torch.eye(N_HAND, device=dev, dtype=dt).expand(B, N_HAND, N_HAND)
        else:
            slot = (torch.arange(N_HAND, device=dev) == N_HAND - 1).to(dt).view(1, N_HAND, 1).expand(B, N_HAND, 1)
        hand = self.hand_in(torch.cat([self._cardf(o['hand_id'], o['hand_form'], dt), o['hand_num'].to(dt), slot], -1))
        ab = self.ab_in(torch.cat([self._cardf(o['ab_id'], torch.zeros_like(o['ab_id']), dt), o['ab_num'].to(dt)], -1))
        opp = self.opp_in(torch.cat([self._cardf(o['opp_id'], o['opp_form'], dt), o['opp_num'].to(dt)], -1))
        if X:
            u = u + self.ext_ent(est.to(dt))
            hand = hand + self.ext_hand(o['hand_ext'].to(dt))
            ab = ab + self.ext_ab(o['ab_ext'].to(dt))
            opp = opp + self.ext_opp(o['opp_ext'].to(dt))
        if self.opp_cycle_proj is not None:
            opp = opp + self.opp_cycle_proj(o['opp_cycle'].to(dt))
        pnum = o['pend_num']                                      # [B, 2, 3]：x/18、y/32、距执行的 tick/20
        pend = self.pend_in(torch.cat([self._cardf(o['pend_id'], torch.zeros_like(o['pend_id']), dt), pnum[..., 2:3].to(dt)], -1))
        lid = o['last_id'][:, :1]
        last = self.last_in(self._cardf(lid, torch.zeros_like(lid), dt))
        # 全局
        dm = (o['deck_id'] > 0).unsqueeze(-1).to(dt)
        dk = self.deck_mlp(self._cardf(o['deck_id'], o['deck_form'], dt)) * dm       # ReLU 输出 ≥ 0，空位乘 0 不影响 max
        deck = torch.cat([dk.sum(1) / dm.sum(1).clamp(min=1), dk.max(1)[0]], -1)
        glob = self.glob_in(torch.cat([o['scal'].to(dt), F.one_hot(o['tstate'].long(), N_TSTATE).to(dt), deck], -1))
        # 坐标（待执行 2、上一个动作 1、单位 N；都是视角坐标归一化到 0–1）
        pxy = torch.cat([pnum[..., :2].float(), o['last_num'][:, None, :2].float(), num[..., 1:3].float()], 1)
        pos = self.pos_in(fourier(pxy).to(dt))
        tt = self.tok_type.to(dt)
        x = torch.cat([glob[:, None] + tt[T_GLOB], hand + tt[T_HAND], ab + tt[T_AB], opp + tt[T_OPP],
                       pend + pos[:, :2] + tt[T_PEND], last + pos[:, 2:3] + tt[T_LAST], u + pos[:, 3:] + tt[T_UNIT]], 1)
        hv, av = o['hand_id'] > 0, o['ab_id'] > 0
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), hv, av, o['opp_id'] > 0, o['pend_id'] > 0, lid > 0, uvalid], 1)
        T, P = x.shape[1], pxy.shape[1]
        C0 = T - P                                                # 前 C0 个词元没有坐标
        pad = torch.zeros(B, 1, 1, T, dtype=dt, device=dev).masked_fill(~valid[:, None, None, :], float('-inf'))   # 全局词元永远有效，不会整行 −inf
        rel = F.pad(self.rel(pxy, pxy, dt), (C0, 0, C0, 0)) if self.rel is not None else None   # [B, 层, 头, T, T]，没有坐标的词元补 0
        if self.interaction is not None:
            # 只写末尾 N×N 的单位区域。复用刚生成的几何偏置，避免每层再补一张 T×T 图。
            interaction = self.interaction(num, unit_stats, dt, combat, self.combat, base_stats, o['scal'][:, 12:14])
            if rel is None:
                rel = F.pad(interaction, (T - N, 0, T - N, 0))
            else:
                rel[..., -N:, -N:].add_(interaction)
            del interaction
        for i, blk in enumerate(self.blocks):
            x = blk(x, pad if rel is None else pad + rel[:, i])
        x = self.out_norm(x)
        # 读出
        xd = x.dtype
        hand_o = x[:, 1:1 + N_HAND] * hv.unsqueeze(-1).to(xd)
        ab_o = x[:, 1 + N_HAND:1 + N_HAND + K] * av.unsqueeze(-1).to(xd)
        uo = x[:, T - N:]
        m = uvalid.unsqueeze(-1).to(xd)
        en = (num[..., ENT_TEAM:ENT_TEAM + 1] > 0.5).to(xd) * m
        own = m - en
        mx = uo.masked_fill(~uvalid.unsqueeze(-1), float('-inf')).max(1)[0]
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))       # 一个有效单位都没有的行（推理补齐的行）
        xf = self.fuse(torch.cat([x[:, 0], (uo * own).sum(1) / own.sum(1).clamp(min=1), (uo * en).sum(1) / en.sum(1).clamp(min=1), mx,
                                  hand_o.flatten(1)], -1))
        if self.opp_encoder is not None:
            start = 1 + N_HAND + K
            add = self.opp_encoder(x[:, start:C0], o['opp_id'] > 0)
            xf = xf + add.to(xf.dtype)
        # 位置头要用的
        if self.arch == 'unit':
            e = self.place_tok(x[:, C0:]) * valid[:, C0:].unsqueeze(-1).to(xd)             # [B, P, C]，空词元置 0
            pc = (pxy[:, :3, 1] * GH).long().clamp(0, GH - 1) * GW + (pxy[:, :3, 0] * GW).long().clamp(0, GW - 1)
            cell = torch.cat([pc, eid[..., 1].long().clamp(0, NCELL - 1)], 1)
            grid = torch.zeros(B, self.place_c, NCELL, dtype=e.dtype, device=dev)
            grid = grid.scatter_add(2, cell.unsqueeze(1).expand(-1, self.place_c, -1), e.transpose(1, 2))
            return xf, grid.view(B, self.place_c, GH, GW), o['gf'][:, F_SPELL_OWN:].to(dt), hand_o, ab_o
        has_pos = (torch.arange(T, device=dev) >= C0).to(dt).expand(B, T)
        meta = torch.cat([valid.to(dt).unsqueeze(-1), has_pos.unsqueeze(-1), F.pad(pxy, (0, 0, C0, 0)).to(dt)], -1)
        return xf, self.pq_mem(x), meta, hand_o, ab_o

    # ---------------- 位置头 ----------------
    def forward(self, o, state=None, place_card=None):
        """同 Net.forward，只是位置头只在选了手牌（place_card 是 1–4）的行上算，其余行的 place 填 0——那些行的落点本来就没人用
        （BC 的位置损失和指标只看出了手牌的行；BC 的一批里这样的行不到两成，位置头又和主干差不多贵）。
        这个结构的位置头里没有批统计，少算几行不改变算了的那些行的结果和梯度。正在录 CUDA Graph 时照旧每行都算（形状不能跟着数据变）。"""
        out, state = self.forward_policy(o, state)
        out['value'] = self.value_from(state[0], o)
        if place_card is not None:
            pc = place_card.long()
            if pc.is_cuda and torch.cuda.is_current_stream_capturing():
                out['place'] = self.place_logits(out, pc)
            else:
                idx = ((pc >= 1) & (pc <= 4)).nonzero().squeeze(1)
                n = idx.numel()
                place = torch.zeros(pc.shape[0], NCELL, device=pc.device)
                if n:
                    # 卷积解码头：行数向上补到 PLACE_STEP 的整数倍（多出的行重复第一行、结果丢掉）。cudnn.benchmark 下卷积每遇到一种新的行数
                    # 都要重新搜一遍算法，行数跟着数据变的话每步都在搜（实测训练吞吐掉到原来的三分之一以下）
                    pad = (-n) % PLACE_STEP if self.arch == 'unit' else 0
                    rows = torch.cat([idx, idx[:1].expand(pad)]) if pad else idx
                    sub = {k: out[k].index_select(0, rows) for k in ('h', 'f16', 'skip', 'hand')}
                    place = place.index_copy(0, idx, self.place_logits(sub, pc.index_select(0, rows))[:n])
                out['place'] = place
        return out, state

    def place_features(self, out, place_card):
        raise NotImplementedError('place_features 是原结构（model.arch = grid）位置头的中间量；这个结构直接用 place_logits')

    def place_logits(self, out, place_card):
        h, hand = out['h'], out['hand']
        B = h.shape[0]
        rep = hand[torch.arange(B, device=h.device), (place_card.long() - 1).clamp(0, 3)]
        cond = torch.cat([h, rep.to(h.dtype)], -1)
        if self.arch == 'unit':
            g = out['f16']
            y = self.place_stem(torch.cat([g, out['skip'].to(g.dtype)], 1)) + self.place_pos
            half = len(self.place_res) // 2
            for i, blk in enumerate(self.place_res):
                if i in (0, half):
                    gamma, beta = self.film[0 if i == 0 else 1](cond).chunk(2, -1)
                    y = F.relu(y * (1 + gamma[:, :, None, None]) + beta[:, :, None, None])
                y = blk(y)
            if not len(self.place_res):
                gamma, beta = self.film[0](cond).chunk(2, -1)
                y = F.relu(y * (1 + gamma[:, :, None, None]) + beta[:, :, None, None])
            return self.place_conv(y).flatten(1).float()
        mem, meta = out['f16'], out['skip']
        dt = self.card_emb.weight.dtype
        x = (self.pq_cell.to(dt) + self.pq_pos(self.cell_ff.to(dt)))[None] + self.pq_cond(cond)[:, None]
        pad = torch.zeros(B, 1, 1, mem.shape[1], dtype=dt, device=mem.device).masked_fill((meta[..., 0] < 0.5)[:, None, None, :], float('-inf'))
        rel = None
        if self.pq_rel is not None:                               # 格子中心和词元之间的相对位置；没有坐标的词元不加偏置
            rel = self.pq_rel(self.cell_xy[None].expand(B, -1, -1), meta[..., 2:4], dt) * meta[:, None, None, None, :, 1]
        for i, blk in enumerate(self.pq_blocks):
            x = blk(x, mem, pad if rel is None else pad + rel[:, i])
        return self.pq_out(self.pq_norm(x)).squeeze(-1).float()


def refresh_stats(net, cfg=None, logic=None):
    """按数据表重算网络里的数值表（换了平衡版本之后用；不改任何学出来的参数）。logic：数据表目录；不给就按 cfg 找（stat_logic）。
    → 数值变了的 (单位行数, 卡牌行数)。"""
    if not getattr(net, 'use_stats', False):
        return 0, 0
    logic = stat_logic(cfg) if logic is None else logic
    changed = []
    with torch.no_grad():
        stats = _policy_stats(logic, getattr(net, 'combat', None) is not None)
        for name, new in zip(('unit_stats', 'card_stats'), stats):
            buf = getattr(net, name)
            new = torch.from_numpy(new).to(buf)
            changed.append(int(((new - buf).abs().sum(1) > 1e-6).sum()))
            buf.copy_(new)
    net.stat_source = logic
    return tuple(changed)
