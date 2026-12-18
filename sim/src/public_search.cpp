// An independent copy of CRSim for public-observation lookahead. Built in
// libcrsearch, never linked into the match engine. The only inputs to a
// PublicTree are immutable tables, seat, public packets and our own actions.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "sim_capi_v2.cpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <atomic>
#include <chrono>
#include <thread>

namespace {
using Packet = const uint32_t*;

int feature(Packet w, int row, int col, int scale) {
    uint32_t bits = w[384 + 32 * row + col / 2];
    bits = col & 1 ? bits & 0xffff0000U : bits << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return std::isfinite(f) ? int(std::lround(std::clamp(f, -4.f, 4.f) * scale)) : 0;
}

int id_at(Packet w, int row) { return w[row] & 65535U; }

struct PublicTree {
    const CrSimV2Tables& ct;
    std::unique_ptr<CrSimV2Battle> root, branch;
    std::vector<std::unique_ptr<CrSimV2Battle>> workers;
    // A beam saves only active states. The large trace and ghost workspaces
    // are reused by the simulation lanes. Node IDs live for one decision.
    struct Node {
        EnvInstanceV2 row{};
        bool live = false;
    };
    std::vector<std::unique_ptr<Node>> beam;
    int beam_size = 0;
    int side = -1;
    int known[8]{};
    int corrections = 0;
    int reveals = 0;
    int misses = 0;
    bool valid = false;

    explicit PublicTree(const CrSimV2Tables* t)
        : ct(*t), root(crsim_v2_battle_create(t)), branch(crsim_v2_battle_create(t)) {}

    // Slots 1..4 and the very next draw are visible. Neither the evaluator's
    // seed nor the true shuffle of the rest of the cycle is used.
    bool update_hand(Packet w) {
        auto& st = root->state;
        auto& ms = st.match.sides[side];
        auto& h = ms.hand;
        bool used[8]{};
        auto find = [&](int id) {
            for (int i = 0; i < 8; ++i)
                if (!used[i] && ct.map_table_card(ms.deck[i].card_id) == id) return i;
            return -1;
        };
        for (int i = 0; i < 4; ++i) {
            const int id = feature(w, i+1, 22, 256);
            const int k = find(id);
            if (id && k < 0) return false;
            h.slots[i] = k;
            if (k >= 0) used[k] = true;
        }
        int tail[8]{}, n = 0;
        const int next = id_at(w, 5);
        if (next > 0 && next < CRSIM_V2_V_CARD) {
            int k = find(ct.v2_card_to_base[next]);
            // Mirror's displayed id can be the copied spell.
            if (feature(w, 5, 12, 4) == CRSIM_V2_FORM_MIRRORED) k = find(kMirrorV2Id);
            if (k >= 0) {
                tail[n++] = k;
                used[k] = true;
            }
        }
        // Keep cards already played in their relative order.
        for (int i = 0; i < h.queue_size; ++i) {
            int k = h.queue[i];
            if (unsigned(k) < 8 && !used[k]) {
                tail[n++] = k;
                used[k] = true;
            }
        }
        for (int i = 0; i < 8; ++i) if (!used[i]) tail[n++] = i;
        std::copy_n(tail, n, h.queue);
        h.queue_size = n;
        int promised = root->engine->promised_elixir(st, side);
        if (w[186] > 100000) return false;
        ms.elixir = std::min(100000, int(w[186]) + ELIXIR_SCALE * promised);
        return true;
    }

    bool init(Packet w, int seat) {
        side = seat;
        valid = false;
        corrections = reveals = misses = 0;
        std::fill_n(known, 8, 0);
        CrSimV2DeckSpec d[2]{};
        for (int a = 0; a < 2; ++a) {
            auto& spec = d[a ^ side];
            spec.card_level = spec.king_level = 11;
            spec.is_modern = feature(w, 0, 55, 1);
            spec.tower_troop_idx = feature(w, 23, a, 256) - CRSIM_V2_CARD_TOWER_OFFSET;
            for (int i = 0; i < 8; ++i) {
                // Placeholder identities never generate an opponent action.
                spec.card_ids[i] = a ? i + 1 : feature(w, 23, 2 + i, 256);
                spec.slot_flags[i] = a ? 0 : feature(w, 23, 10 + i, 2);
            }
        }
        if (crsim_v2_battle_init_deck(root.get(), 12345, 1, 2, &d[0], &d[1])) return false;
        valid = true;
        return true;
    }

    // Materialise a card only once it has appeared in the public event log.
    int reveal(int base, int form) {
        const int opp = 1 - side;
        auto& st = root->state;
        auto& ms = st.match.sides[opp];
        auto& h = ms.hand;
        int index = -1;
        for (int i = 0; i < 8; ++i) if (known[i] == base) index = i;
        if (index < 0) {
            for (int k : h.slots) if (k >= 0 && !known[k]) { index = k; break; }
            if (index < 0)
                for (int i = 0; i < 8; ++i) if (!known[i]) { index = i; break; }
            if (index < 0) return -1;
            known[index] = base;
            ms.deck[index] = root->engine->match_card(ct.v2_card_to_table_card[base]);
            ms.slot_flags[index] = 0;
            ms.evolution_counts[index] = 0;
            // Avoid map collisions with unrevealed placeholders.
            for (int i = 0; i < 8; ++i) if (!known[i] && ms.deck[i].card_id == ms.deck[index].card_id) {
                int id = 9;
                while (std::find(known, known+8, id) != known+8) ++id;
                ms.deck[i] = root->engine->match_card(ct.v2_card_to_table_card[id]);
            }
        }
        if (h.slot_of(index) < 0) {
            int swap = 0;
            for (int i = 0; i < 4; ++i) if (h.slots[i] >= 0 && !known[h.slots[i]]) swap = i;
            for (int i = 0; i < h.queue_size; ++i) if (h.queue[i] == index) {
                if (h.slots[swap] < 0) {
                    h.slots[swap] = index;
                    for (int k = i; k+1 < h.queue_size; ++k) h.queue[k] = h.queue[k+1];
                    --h.queue_size;
                } else std::swap(h.slots[swap], h.queue[i]);
                break;
            }
        }
        const auto& mc = ms.deck[index];
        if (form == CRSIM_V2_FORM_EVO) {
            ms.slot_flags[index] = SLOT_FLAG_EVOLUTION;
            ms.evolution_counts[index] = std::max(1, mc.form_row(MatchCard::EVO_FORM).dark_elixir_cost);
        } else if (form == CRSIM_V2_FORM_HERO) {
            ms.slot_flags[index] = SLOT_FLAG_HERO;
        } else if (ms.is_evolved(index)) {
            ms.evolution_counts[index] = 0;
        }
        auto ref = mc.form_row(form == CRSIM_V2_FORM_HERO ? MatchCard::HERO_FORM : MatchCard::BASIC_FORM);
        int uid = ct.tables.cards[ref.valid ? ref.card_id : mc.card_id].champion_unit_id;
        if (uid >= 0) {
            for (auto& slot : st.champion_slots[opp]) {
                if (slot.deck_index == index) break;
                if (slot.champion_unit_id >= 0) continue;
                slot.champion_unit_id = uid;
                slot.deck_index = index;
                int ability = ct.tables.units[uid].ability_id;
                if (ability >= 0) slot.cooldown_full_ms = ct.tables.abilities[ability].cooldown_ms;
                break;
            }
        }
        return index;
    }

    bool inject(Packet w, int i) {
        auto& st = root->state;
        auto& eng = *root->engine;
        const int opp = side ^ 1, row = 24+i, id = id_at(w, row);
        const int run = st.tick, given = std::max(0, run-20);
        auto& ms = st.match.sides[opp];
        const int cost = feature(w, row, 4, 10);
        ms.elixir = std::max(ms.elixir, cost * ELIXIR_SCALE);
        if (feature(w, row, 9, 1)) {
            for (int slot = 0; slot < 2; ++slot) {
                const auto& cs = st.champion_slots[opp][slot];
                if (cs.champion_unit_id < 0) continue;
                int ab = ct.tables.units[cs.champion_unit_id].ability_id;
                if (ct.map_ability_row(ab) != id) continue;
                int obj = eng.champion_unit_id(st, opp, slot);
                if (obj >= 0) return eng.queue_ability(st, given, run, opp, obj);
            }
            return false;
        }
        const int form = feature(w, row, 8, 4);
        if (id <= 0 || id >= CRSIM_V2_V_CARD || !feature(w, row, 11, 1)) return false;
        const int base = form == CRSIM_V2_FORM_MIRRORED ? kMirrorV2Id : ct.v2_card_to_base[id];
        if (base < 1 || base > 124 || ct.v2_card_to_table_card[base] < 0) return false;
        const int index = reveal(base, form);
        if (index < 0) return false;
        const auto& mc = ms.deck[index];
        const int x0 = w[350+i] & 65535, y0 = w[350+i] >> 16;
        const int x = side ? 18000-x0 : x0, y = side ? 32000-y0 : y0;
        if (x < 0 || y < 0 || x > 18000 || y > 32000) return false;
        bool ok;
        if (mc.mirror) ok = eng.queue_mirror(st, given, run, opp, mc.card_id, 11, x, y);
        else if (mc.variant.valid) {
            int choice = -1;
            for (int j = 0; j < mc.variant.option_count; ++j)
                if (mc.variant.options[j].cost == cost) choice = j;
            ok = eng.queue_variant(st, given, run, opp, mc.card_id, choice, 11, x, y);
        } else ok = eng.queue_play(st, given, run, opp, mc.card_id, 11, x, y);
        // The public simulator resolves simultaneous orders blue before red.
        if (ok && opp == 0) {
            int j = st.commands.count - 1;
            while (j > 0 && st.commands.items[j-1].run_tick >= run &&
                   st.commands.items[j-1].side == 1) {
                std::swap(st.commands.items[j-1], st.commands.items[j]);
                --j;
            }
        }
        return ok;
    }

    // Random spawns can differ from our fixed-seed replica. First reserve all
    // exact matches, then reconcile nearby visible units of the same type
    // and side. Allow a larger radius for spread-out summons with a matching
    // source or when both are visibly still deploying at full health.
    void align_units(Packet w) {
        auto& st = root->state;
        bool taken[48]{};
        auto adjust = [&](CharacterSlot& c, int j, int dx, int dy) {
            taken[j] = true;
            c.x += dx;
            c.y += dy;
            if (dx) c.prev_x = std::clamp(c.prev_x + dx, 0, ARENA_W);
            if (dy) c.prev_y = std::clamp(c.prev_y + dy, 0, ARENA_H);
            if (c.has_hit_points && c.hp.maximum > 0) {
                int hp = feature(w, 40+j, 5, c.hp.maximum);
                // Preserve exact integer health whenever the published
                // round-to-nearest-even BF16 health fraction agrees.
                const float ratio = float(c.hp.hit_points) / c.hp.maximum;
                uint32_t raw;
                std::memcpy(&raw, &ratio, sizeof raw);
                const uint32_t rounded = (raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16;
                if (hp > 0 && hp <= c.hp.maximum && rounded != (w[384+32*(40+j)+2] >> 16))
                    c.hp.hit_points = hp;
            }
        };
        int pending[MAX_ENTITIES]{}, n = 0;
        for (int i = 0; i < st.holder.live_count; ++i) {
            const auto& er = st.holder.live[i];
            if (er.kind != KIND_CHARACTER) continue;
            auto& c = st.characters[er.slot];
            if (!c.alive || c.is_tower) continue;
            int id = 256 + CRSIM_V2_ENT_UNIT_OFFSET + c.unit_id;
            int x = side ? ARENA_W-c.x : c.x, y = side ? ARENA_H-c.y : c.y;
            bool found = false;
            for (int j = 6; j < 48 && id_at(w, 40+j); ++j) {
                if (taken[j] || id_at(w,40+j) != id || (w[192+j]&65535) != unsigned(x)
                        || (w[192+j]>>16) != unsigned(y)
                        || feature(w,40+j,0,1) != int((c.side&1)==side)) continue;
                adjust(c,j,0,0);
                found = true;
                break;
            }
            if (!found) pending[n++] = i;
        }
        for (int i = 0; i < n; ++i) {
            const auto& er = st.holder.live[pending[i]];
            auto& c = st.characters[er.slot];
            const auto* origin = root->row.history.find(er.id);
            int id = 256 + CRSIM_V2_ENT_UNIT_OFFSET + c.unit_id;
            int match = -1, dx = 0, dy = 0, best = 9000*9000;
            bool present = false;
            for (int j = 6; j < 48 && id_at(w,40+j); ++j) {
                if (taken[j] || id_at(w,40+j) != id || feature(w,40+j,0,1) != int((c.side&1)==side))
                    continue;
                present = true;
                int x = w[192+j]&65535, y = w[192+j]>>16;
                if (x > ARENA_W || y > ARENA_H) continue;
                int u = (side ? ARENA_W-x : x) - c.x, v = (side ? ARENA_H-y : y) - c.y;
                const bool same_source = origin && origin->vid > 0 && !c.building &&
                                         origin->vid == feature(w,40+j,57,256);
                const bool deploying = c.state == GridEntityState::DEPLOYING ||
                                       c.state == GridEntityState::WAITING_TO_DEPLOY || c.deploy_countdown > 0;
                const bool spawn = deploying && !c.building && c.has_hit_points &&
                                   c.hp.hit_points == c.hp.maximum && feature(w,40+j,16,1) &&
                                   feature(w,40+j,5,256) == 256;
                const int radius = (same_source || spawn) ? 9000 : 2500;
                if (std::abs(u) > radius || std::abs(v) > radius) continue;
                int d = u*u+v*v;
                if (d < best && d < radius*radius) { best = d; match = j; dx = u; dy = v; }
            }
            if (match >= 0) {
                adjust(c,match,dx,dy);
            } else if (!present && !id_at(w,87) && c.has_hit_points) {
                // A projectile with a stochastic path may have killed the real
                // unit. Only retire an extra simulated unit when the complete
                // visible list fits. CRSim drains removals on its next step.
                c.hp.hit_points = 0;
                c.alive = false;
                c.timers.removal_requested = true;
            }
        }
    }

    bool observe(Packet w) {
        beam_size = 0;
        auto& st = root->state;
        const int tick = int(w[177]);
        if (!valid || tick < st.tick || tick > 7200) return false;
        for (int i = 15; i >= 0; --i) {
            if (!id_at(w, 24+i)) continue;
            // The ledger records post-step time, but commands execute at pre-step time.
            const int run = tick - feature(w, 24+i, 3, 600) - 1;
            if (run < st.tick || run >= tick) continue;
            if (crsim_v2_battle_step(root.get(), run - st.tick) || root->have_terminal) return false;
            ++reveals;
            if (!inject(w, i)) ++misses;
        }
        if (crsim_v2_battle_step(root.get(), tick-st.tick) || root->have_terminal) return false;
        if (!update_hand(w)) return false;
        align_units(w);
        TowerReadout tw{};
        read_detailed_towers(*root->engine, st, tw);
        const TowerSlots towers(tw);
        for (int i = 0; i < 6; ++i) {
            const int slot = towers.slot[self_tower_to_world_idx(side, i)];
            const int hp = int(w[179+i]);
            if (slot < 0 || !st.characters[slot].alive) {
                if (hp > 0) return false;
                continue;
            }
            auto& c = st.characters[slot];
            if (c.hp.hit_points == hp) continue;
            ++corrections;
            if (!hp || hp > c.hp.maximum) return false;
            c.hp.hit_points = hp;
        }
        return true;
    }

    int pack(CrSimV2Battle& b, int viewer, uint32_t* words, uint32_t* oracle = nullptr) {
        auto& row = b.have_terminal ? *b.terminal : b.row;
        BoardV4 board(*b.engine, row.state);
        SeatV4 seat{ct, *b.engine, row, *b.ghost_scratch[1], viewer, board.tw, board.masks,
                    board.mask_n, board.topo_hash, nullptr, nullptr, true, false, false, 60, 1, words};
        RowStatsV4 stats;
        write_seat_v4(seat, *b.ghost_scratch[0], b.trace.get(), oracle, stats, false, nullptr);
        if (stats.fault) return -1;
        if (!b.have_terminal) return 0;
        int winner = row.state.match.winner;
        return winner == viewer ? 1 : winner == (viewer^1) ? 2 : 3;
    }

    int simulate(CrSimV2Battle& b, int slot, int tile, int ticks, uint32_t* words,
                 uint32_t* predicted_view, const int* response, int responder) {
        if (crsim_v2_battle_clone_active(root.get(), &b)) return -1;
        if (slot && crsim_v2_battle_submit_action(&b, side, slot, tile, nullptr)) return -1;
        if (crsim_v2_battle_step(&b, ticks)) return -1;
        if (predicted_view) {
            if (b.have_terminal) return -1;
            return pack(b, responder, words, predicted_view);
        }
        if (response && !b.have_terminal) {
            if (response[0] && crsim_v2_battle_submit_action(&b, responder, response[0], response[1], nullptr))
                return -1;
            if (crsim_v2_battle_step(&b, response[2])) return -1;
        }
        return pack(b, side, words);
    }

    int advance(CrSimV2Battle& b, const int* a, int mode, int player,
                uint32_t* words, uint32_t* oracle) {
        auto& node = *beam[a[0]];
        if (mode == 0) {
            if (crsim_v2_battle_clone_active(root.get(), &b)) return -1;
        } else {
            if (!node.live) return -1;
            node.row.clone_to(b.row);
            b.have_terminal = false;
            b.has_decks = true;
        }
        if (mode == 1) return pack(b, player, words, oracle);
        node.live = false;
        if (a[1] && crsim_v2_battle_submit_action(&b, player, a[1], a[2], nullptr)) return -1;
        if (crsim_v2_battle_step(&b, a[3])) return -1;
        if (!b.have_terminal) {
            b.row.clone_to(node.row);
            node.live = true;
        }
        return pack(b, side, words, oracle);
    }
};
} // namespace

extern "C" {
CRSIM_V2_API CrSimV2Tables* crsearch_tables(const char* file, const int* ids, const int* abilities, const int* towers) {
    return crsim_v2_tables_load(file, ids, abilities, towers);
}
CRSIM_V2_API void crsearch_tables_free(CrSimV2Tables* ct) { crsim_v2_tables_free(ct); }
CRSIM_V2_API PublicTree* crsearch_create(const CrSimV2Tables* ct) {
    if (!ct) return nullptr;
    try {
        auto t = std::make_unique<PublicTree>(ct);
        return t->root && t->branch ? t.release() : nullptr;
    } catch (...) { return nullptr; }
}
CRSIM_V2_API void crsearch_free(PublicTree* t) { delete t; }
CRSIM_V2_API int crsearch_workers(PublicTree* t, int count) {
    if (!t || count < 1 || count > 8) return -1;
    // Allocate independent scratch states once, outside the decision clock.
    try {
        std::vector<std::unique_ptr<CrSimV2Battle>> fresh;
        for (int i = 1; i < count; ++i) {
            std::unique_ptr<CrSimV2Battle> b(crsim_v2_battle_create(&t->ct));
            if (!b) return -1;
            fresh.push_back(std::move(b));
        }
        t->workers.swap(fresh);
        return 0;
    } catch (...) { return -1; }
}
CRSIM_V2_API int crsearch_observe(PublicTree* t, Packet w, int reset_seat, int* stats) {
    if (!t || !w || !stats || reset_seat < -1 || reset_seat > 1) return -1;
    try {
        if (reset_seat >= 0 && !t->init(w, reset_seat)) return -1;
        t->valid = t->observe(w);
        stats[0] = t->corrections;
        stats[1] = t->reveals;
        stats[2] = t->misses;
        stats[3] = t->root->state.tick;
        return t->valid ? 0 : 1;
    } catch (...) { t->valid = false; return -1; }
}
CRSIM_V2_API int crsearch_commit(PublicTree* t, int slot, int tile) {
    if (!t || !t->valid) return -1;
    t->beam_size = 0;
    auto rc = crsim_v2_battle_submit_action(t->root.get(), t->side, slot, tile, nullptr);
    if (rc) t->valid = false;
    return rc;
}
CRSIM_V2_API int crsearch_snapshot(PublicTree* t, uint32_t* w) {
    if (!t || !w || !t->valid) return -1;
    try { return t->pack(*t->root, t->side, w); } catch (...) { return -1; }
}
// The second player's hand is a hypothesis reconstructed from public
// reveals. Do not present the neural net with any placeholder identities.
CRSIM_V2_API int crsearch_revealed(PublicTree* t) {
    return t && t->valid && std::find(t->known, t->known+8, 0) == t->known+8;
}
// Mode 0 starts a beam, 1 reads a policy packet, 2 advances surviving nodes.
// Different workers must never read/write the same node during a call.
CRSIM_V2_API int crsearch_beam(PublicTree* t, int n, const int* rows, int mode, int enemy,
                             uint32_t* words, uint32_t* oracle, int* status, int max_us) {
    if (!t || !t->valid || !rows || !words || !status || n < 1 || n > 128 ||
        unsigned(mode) > 2 || unsigned(enemy) > 1 || (mode == 1 && !oracle) ||
        (enemy && (!mode || !crsearch_revealed(t)))) return -1;
    using namespace std::chrono;
    const auto start = steady_clock::now();
    bool used[128]{};
    for (int i = 0; i < n; ++i) {
        const auto* a = rows + 4*i;
        if (a[0] < 0 || a[0] >= (mode ? t->beam_size : n) || used[a[0]] ||
            unsigned(a[1]) > 6 || unsigned(a[2]) > 575 || unsigned(a[3]) > 240) return -1;
        used[a[0]] = true;
    }
    if (!mode) {
        t->beam_size = 0;
        try {
            while (int(t->beam.size()) < n) t->beam.push_back(std::make_unique<PublicTree::Node>());
        } catch (...) { return -1; }
        for (int i = 0; i < n; ++i) t->beam[i]->live = false;
        t->beam_size = n;
    }
    const int player = t->side ^ enemy;
    std::atomic<int> next{0};
    auto run = [&](CrSimV2Battle* battle) {
        while (next.load(std::memory_order_relaxed) < n) {
            if (max_us > 0 && steady_clock::now()-start >= microseconds(max_us)) return;
            int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            try {
                status[i] = t->advance(*battle, rows + 4*i, mode, player, words + core_v4*i,
                                       oracle ? oracle + dense_v4*i : nullptr);
            } catch (...) { status[i] = -1; }
        }
    };
    std::thread threads[7];
    int spawned = 0;
    for (const auto& battle : t->workers) {
        if (spawned + 1 >= n) break;
        try { threads[spawned] = std::thread(run, battle.get()); }
        catch (...) { break; }
        ++spawned;
    }
    run(t->branch.get());
    for (int j = 0; j < spawned; ++j) threads[j].join();
    return std::min(n, next.load(std::memory_order_relaxed));
}
CRSIM_V2_API int crsearch_expand_v3(PublicTree* t, int n, const int* choices, uint32_t* words,
                                  int* status, int max_us, uint32_t* predicted_views,
                                  const int* responses, int self_followup) {
    if (!t || !t->valid || !choices || !words || !status || n < 1 || n > 4096) return -1;
    if (predicted_views && responses) return -1;
    if ((predicted_views || responses) && !self_followup && !crsearch_revealed(t)) return -1;
    const int responder = self_followup ? t->side : 1-t->side;
    using namespace std::chrono;
    const auto start = steady_clock::now();
    for (int i = 0; i < n; ++i) {
        const int* a = choices + i * 3;
        if (unsigned(a[0]) > 6 || unsigned(a[1]) > 575 || unsigned(a[2]) > 240) return -1;
        const int* r = responses ? responses + i * 3 : nullptr;
        if (r && (unsigned(r[0]) > 6 || unsigned(r[1]) > 575 || unsigned(r[2]) > 240)) return -1;
    }
    // Each lane gets its own battle, masks, ghost scratch and event history.
    // Claims form a prefix. Every claimed action completes before returning,
    // so a truncated batch still agrees with the serial proposal order.
    std::atomic<int> next{0};
    auto run = [&](CrSimV2Battle* battle) {
        while (next.load(std::memory_order_relaxed) < n) {
            if (max_us > 0 && steady_clock::now() - start >= microseconds(max_us)) return;
            int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            const int* a = choices + i * 3;
            const int* r = responses ? responses + i * 3 : nullptr;
            try { status[i] = t->simulate(*battle, a[0], a[1], a[2], words + core_v4 * i,
                                          predicted_views ? predicted_views + dense_v4 * i : nullptr,
                                          r, responder); }
            catch (...) { status[i] = -1; }
        }
    };
    std::thread threads[7];
    int spawned = 0;
    for (const auto& battle : t->workers) {
        if (spawned + 1 >= n) break;
        try { threads[spawned] = std::thread(run, battle.get()); }
        catch (...) { break; }  // The calling thread can finish alone.
        ++spawned;
    }
    run(t->branch.get());
    for (int j = 0; j < spawned; ++j) threads[j].join();
    return std::min(n, next.load(std::memory_order_relaxed));
}
} // extern "C"
