// Boomerang Brawl bot - original single-file C++17 implementation
// Uses only official dart.hpp and C++ standard library.
#include "dart.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

using namespace dart;
using std::array;
using std::vector;

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr int HORIZON = 14;
constexpr int FUTURE = 22;
constexpr int NMODELS = 13;
constexpr int HIST = 96;
constexpr int EP_CAP = 64;

struct Vec2 {
    double x = 0.0, y = 0.0;
    Vec2 operator+(Vec2 b) const { return {x + b.x, y + b.y}; }
    Vec2 operator-(Vec2 b) const { return {x - b.x, y - b.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    double dot(Vec2 b) const { return x * b.x + y * b.y; }
    double cross(Vec2 b) const { return x * b.y - y * b.x; }
    double sq() const { return x * x + y * y; }
    double len() const { return std::sqrt(sq()); }
    Vec2 unit(double L = 1.0) const {
        double l = len();
        return l > 1e-6 ? (*this) * (L / l) : Vec2{0.0, 0.0};
    }
    Vec2 perpL() const { return {-y, x}; }
};

inline Vec2 v2(i64 x, i64 y) { return {double(x), double(y)}; }
inline Vec2 ppos(const Player& p) { return v2(p.x, p.y); }
inline Vec2 pvel(const Player& p) { return v2(p.vx, p.vy); }
inline Vec2 dpos(const Dart& d) { return v2(d.x, d.y); }
inline double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
inline i64 iround(double v) { return static_cast<i64>(std::llround(v)); }

// Squared distance from segment a->b to origin
inline double seg_origin_sq(Vec2 a, Vec2 b) {
    Vec2 d = b - a;
    double dd = d.sq();
    if (dd <= 1e-9) return a.sq();
    double u = -a.dot(d);
    if (u <= 0.0) return a.sq();
    if (u >= dd) return b.sq();
    Vec2 p = a + d * (u / dd);
    return p.sq();
}

struct SimBody {
    i64 x = 0, y = 0, vx = 0, vy = 0, ax = 0, ay = 0;
    int st = S_FREE, timer = 0;
    SimBody() = default;
    explicit SimBody(const Player& p)
        : x(p.x), y(p.y), vx(p.vx), vy(p.vy), ax(p.ax), ay(p.ay), st(int(p.st)), timer(int(p.timer)) {}
    Vec2 pos() const { return v2(x, y); }
    Vec2 vel() const { return v2(vx, vy); }
};

struct Seg {
    Vec2 a{}, b{};
    bool on = false;
};

struct PhaseTerrain {
    Map map;
    vector<float> room;       // distance to nearest wall or pit (mm)
    vector<float> pitDist;    // distance to nearest pit (mm)
    vector<float> core;       // weighted distance to final safe zone (mm)
    vector<float> brush;      // grass concealment quality
    vector<char> wallNear;    // within 2 cells of wall
    vector<char> usable;      // floor or grass
    vector<int> wallPrefix;   // 2D prefix sum of wall cells
    struct Edge {
        int to;
        float cost;  // meters-equivalent
        bool isDash;
    };
    vector<vector<Edge>> edges;

    int idx(int x, int y) const { return y * map.nx + x; }
    int idx(Vec2 p) const {
        int gx = std::clamp(int(fdiv(iround(p.x), CELL)), 0, map.nx - 1);
        int gy = std::clamp(int(fdiv(iround(p.y), CELL)), 0, map.ny - 1);
        return gy * map.nx + gx;
    }
    bool wallsInBox(int x0, int y0, int x1, int y1) const {
        int str = map.nx + 1;
        x0 = std::clamp(x0, 0, map.nx);
        y0 = std::clamp(y0, 0, map.ny);
        x1 = std::clamp(x1 + 1, 0, map.nx);
        y1 = std::clamp(y1 + 1, 0, map.ny);
        if (x1 <= x0 || y1 <= y0) return false;
        return wallPrefix[y1 * str + x1] - wallPrefix[y1 * str + x0] -
               wallPrefix[y0 * str + x1] + wallPrefix[y0 * str + x0] > 0;
    }
    double sample(const vector<float>& arr, Vec2 p) const {
        double gx = std::clamp(p.x / double(CELL) - 0.5, 0.0, double(map.nx - 1));
        double gy = std::clamp(p.y / double(CELL) - 0.5, 0.0, double(map.ny - 1));
        int x = int(gx), y = int(gy);
        int xx = std::min(x + 1, map.nx - 1), yy = std::min(y + 1, map.ny - 1);
        double fx = gx - x, fy = gy - y;
        return (1.0 - fx) * ((1.0 - fy) * arr[idx(x, y)] + fy * arr[idx(x, yy)]) +
               fx * ((1.0 - fy) * arr[idx(xx, y)] + fy * arr[idx(xx, yy)]);
    }
};

struct SelfHist {
    Player me;
    Dart dart;
    Action act;
};

struct ThreatArc {
    array<Seg, HORIZON> seg{};
    double weight = 0.0;
    bool known = false;
    bool returning = false;
    int owner = -1;
    int signal = 0;  // relative tick when we would observe this shot
};

struct RushThreat {
    Vec2 center{}, aim{}, heading{};
    double weight = 0.0;
    int owner = -1;
    int hitTick = 0;  // relative tick j where melee hits (at path.p[j+1])
};

struct MotionHyp {
    array<SimBody, FUTURE + 1> b{};
    array<SimBody, MAX_DELAY + 1> hist{};
    double w = 0.0;
};

struct ForecastEntry {
    int time = -1000;
    int ctx = 0;
    Vec2 loc{};
    array<array<Vec2, 3>, NMODELS> pred{};
};

struct EpisodeSample {
    int t = -1000;
    Vec2 pos{};
    Vec2 refAxis{};  // unit vector toward nearest opponent at time t
    double dist = 0.0;
    double vRad = 0.0, vTan = 0.0;
    bool armed = true;
    bool valid = false;
    // Observed local-frame displacements at +4, +8, +12
    array<Vec2, 3> dispLocal{};
    array<bool, 3> filled{};
};

struct EnemyMem {
    array<ForecastEntry, HIST> rec{};
    double success[5][NMODELS]{};
    array<double, 6> aimSkill{};
    int shots = 0, lastShot = -1000;
    int parries = 0, lastParry = -1000;
    int freeNearTicks = 0;
    int observedThrows = 0;
    // Episodic pattern ring buffer
    array<EpisodeSample, EP_CAP> ep{};
    int epHead = 0;
    int epCount = 0;
};

struct GrassFog {
    int entry = -10000;
    int phase = -1;
    vector<float> reach;
    array<Vec2, 4> center{};
    array<double, 4> weight{};
    double spread = 0.0;
};

struct EvasionPath {
    array<Vec2, FUTURE + 1> pt{};
};

struct TrackedAgent {
    Player obsP;
    array<MotionHyp, NMODELS> hyp;
    array<array<EvasionPath, 4>, NMODELS> evade{};
    double conf = 1.0;
    double dist = 0.0;
    double occupied = 0.0;
    bool active = false;
    bool enemy = false;
    bool hand = false;
    int ready = 100;  // relative tick when armed
};

struct CandRoute {
    Vec2 move{};
    Vec2 aim{};
    int action = A_NONE;
    double score = -1e20;
    int follow = -1;   // relative tick to issue A_MELEE
    int parryIdx = -1; // index into threats for parry aiming
    int turnAt = -1;   // relative tick to change movement to turnMove
    Vec2 turnMove{};
};

struct SimPath {
    array<Vec2, HORIZON + 1> p{};
    array<int, HORIZON + 1> st{};
    double terrainPenalty = 0.0;
    int pickupTick = 99;
};

struct BestShot {
    Vec2 dir{};
    double quality = 0.0;
    int target = -1;
};

struct Bot {
    const GameInfo* gi = nullptr;
    const Config* cf = nullptr;
    const Obs* obs = nullptr;

    vector<PhaseTerrain> terrains;
    vector<int> escapeWalk;   // latest tick to start walking to final safe zone
    vector<int> escapeDash;   // latest tick to start walking+dashing to final safe zone
    int finalSafeWave = -1;   // -1 if permanent cells exist, else max wave

    array<Vec2, 32> compass{};
    array<SelfHist, HIST> myHist{};
    array<Player, MAXP> lastVis{};
    array<int, MAXP> lastVisT{};
    array<TrackedAgent, MAXP> agents{};
    array<EnemyMem, MAXP> mem{};
    array<GrassFog, MAXP> fog{};

    // Zero-delay inference records
    array<int, MAXP> contactT{};
    array<Vec2, MAXP> contactPos{};
    array<int, MAXP> parryStunUntil{};
    array<Vec2, MAXP> parryPos{};
    array<int, MAXP> clashT{};
    array<Vec2, MAXP> clashPos{};

    vector<ThreatArc> threats;
    vector<RushThreat> rushes;
    vector<float> stratField;
    int stratPhase = -1, stratTime = -100, stratDartSt = -1;

    vector<i64> kickDisp;
    struct KickCacheEntry {
        int x = 0, y = 0, vx = 0, vy = 0, keyT = -1;
        bool fatal = false;
    };
    mutable array<KickCacheEntry, 4096> kickCache{};
    mutable int wallSlideCalls = 0;

    int now = 0, lag = 0, seat = 0, n = 0, aliveEnemies = 0, focus = -1;
    Vec2 here{}, home{}, prevMove{};
    double nearestDist = 30000.0;
    double recoveryFactor = 1.0;
    double pressure = 0.0;
    double flank = 0.0;
    int wallBlockedTicks = 0;
    double hitRad = 720.0;
    bool isNarrowMap = false;
    array<double, FUTURE + 1> flightDist{};

    // --- Helpers ---
    int phaseOf(int t) const {
        if (t < cf->col_start) return 0;
        return std::min(int(terrains.size()) - 1, 1 + int((t - cf->col_start) / cf->col_every));
    }
    const PhaseTerrain& terrainAt(int t) const { return terrains[phaseOf(t)]; }
    bool isPit(Vec2 p, int t) const {
        return cell_of_point(*cf, gi->M(), iround(p.x), iround(p.y), t) == C_PIT;
    }
    bool hasWall(Vec2 a, Vec2 b, int t) const {
        return wall_between(terrainAt(t).map, iround(a.x), iround(a.y), iround(b.x), iround(b.y));
    }
    bool kickProtected(const SimBody& b) const {
        return b.st == S_STUN || (b.st == S_FREE && b.timer > 0);
    }
    Vec2 selfAt(int t) const {
        return t >= now ? here : ppos(myHist[std::max(0, t) % HIST].me);
    }

    // --- Single-body physics matching dart.hpp ---
    void applyAction(SimBody& b, int act, Vec2 aim, bool hasDart) const {
        bool dashCancel = (b.st == S_DASH && cf->dash_slash && b.timer > cf->dash_post &&
                           b.timer <= cf->dash_post + cf->dash_t && act == A_MELEE);
        if (b.st != S_FREE && !dashCancel && b.st != S_RECALL) return;
        if (act == A_NONE) return;
        Vec2 d = aim.unit(1000.0);
        b.ax = iround(d.x);
        b.ay = iround(d.y);
        if (act == A_DASH) {
            b.st = S_DASH;
            b.timer = int(cf->dash_pre + cf->dash_t + cf->dash_post);
        } else if (act == A_THROW) {
            b.st = S_THROW;
            b.timer = int(cf->throw_pre);
        } else if (act == A_MELEE) {
            b.st = hasDart ? S_SLASH : S_KICK;
            b.timer = int(hasDart ? cf->slash_pre : cf->kick_pre);
        } else if (act == A_RECALL && b.st != S_RECALL) {
            b.st = S_RECALL;
            b.timer = int(cf->recall_pre);
        }
    }

    // Returns true if alive (not in pit) after step t
    bool stepBody(SimBody& b, Vec2 moveDir, int t) const {
        const PhaseTerrain& z = terrainAt(t);
        bool dashMoving = (b.st == S_DASH && b.timer > cf->dash_post && b.timer <= cf->dash_post + cf->dash_t);
        bool airborne = (dashMoving && b.timer > cf->dash_post + 1) || (b.st == S_STUN && b.timer > 1);
        i64 vx, vy;
        if (dashMoving) {
            vx = rdiv(b.ax * cf->dash_v, UNIT);
            vy = rdiv(b.ay * cf->dash_v, UNIT);
        } else if (b.st == S_STUN) {
            vx = b.vx;
            vy = b.vy;
        } else {
            double spd = (b.st == S_FREE) ? double(cf->run_v)
                       : (b.st == S_THROW || b.st == S_THROWN) ? (double(cf->run_v) * cf->throw_move / 100.0)
                       : 0.0;
            Vec2 tgt = moveDir * spd;
            vx = iround(tgt.x);
            vy = iround(tgt.y);
            i64 dx = vx - b.vx, dy = vy - b.vy;
            i64 d2 = dx * dx + dy * dy;
            if (d2 >= (cf->acc + 1) * (cf->acc + 1)) {
                i64 l = isqrt(d2);
                if (l > 0) {
                    vx = b.vx + rdiv(dx * cf->acc, l);
                    vy = b.vy + rdiv(dy * cf->acc, l);
                }
            }
        }
        if (z.wallNear[z.idx(b.pos())] || z.wallNear[z.idx(v2(b.x + vx, b.y + vy))]) {
            move_body(z.map, cf->body_r, b.x, b.y, vx, vy);
        } else {
            b.x += vx;
            b.y += vy;
        }
        b.vx = vx;
        b.vy = vy;
        if (dashMoving && b.timer == cf->dash_post + 1) {
            b.vx = rdiv(vx * cf->run_v, imax(1, cf->dash_v));
            b.vy = rdiv(vy * cf->run_v, imax(1, cf->dash_v));
        } else if (b.st == S_STUN) {
            b.vx = rdiv(vx * cf->kick_keep, 1000);
            b.vy = rdiv(vy * cf->kick_keep, 1000);
        }
        if (b.st != S_FREE && b.st != S_DEAD && --b.timer <= 0) {
            if (b.st == S_THROW) {
                b.st = S_THROWN;
                b.timer = int(cf->throw_post);
            } else if (b.st == S_SLASH) {
                b.st = S_SLASHED;
                b.timer = int(cf->slash_post);
            } else if (b.st == S_KICK) {
                b.st = S_KICKED;
                b.timer = int(cf->kick_post);
            } else {
                b.timer = (b.st == S_STUN) ? 1 : 0;
                b.st = S_FREE;
            }
        } else if (b.st == S_FREE && b.timer > 0) {
            --b.timer;
        }
        return airborne || !isPit(b.pos(), t);
    }

    void predictBodyStep(SimBody& b, Vec2 intent, int t) const {
        SimBody old = b;
        if (stepBody(b, intent, t)) return;
        if (old.st == S_FREE || old.st == S_THROW || old.st == S_THROWN) {
            SimBody bx = old, by = old;
            bool okx = stepBody(bx, {intent.x, 0.0}, t);
            bool oky = stepBody(by, {0.0, intent.y}, t);
            if (okx && (!oky || (bx.pos() - old.pos()).sq() > (by.pos() - old.pos()).sq())) {
                b = bx;
            } else if (oky) {
                b = by;
            } else {
                b.x = old.x;
                b.y = old.y;
                b.vx = b.vy = 0;
            }
        } else {
            b.x = old.x;
            b.y = old.y;
        }
    }

    // Exact kick landing check (fast table when wall-free, cached 12-step wall-slide otherwise)
    bool kickLandsInPit(Vec2 victim, Vec2 dir, int firstTick) const {
        Vec2 v = dir.unit(double(cf->kick_v));
        int vx = int(iround(v.x)), vy = int(iround(v.y));
        int x = int(iround(victim.x)), y = int(iround(victim.y));
        int lastTick = firstTick + int(cf->kick_stun) - 1;
        i64 ex = x + (vx < 0 ? -1 : 1) * kickDisp[std::min<int>(int(cf->kick_v), std::abs(vx))];
        i64 ey = y + (vy < 0 ? -1 : 1) * kickDisp[std::min<int>(int(cf->kick_v), std::abs(vy))];
        i64 pad = cf->body_r + 2;
        const PhaseTerrain& z = terrainAt(firstTick);
        if (!z.wallsInBox(cell_index(std::min<i64>(x, ex) - pad), cell_index(std::min<i64>(y, ey) - pad),
                          cell_index(std::max<i64>(x, ex) + pad), cell_index(std::max<i64>(y, ey) + pad))) {
            return cell_of_point(*cf, gi->M(), ex, ey, lastTick) == C_PIT;
        }
        int tx = int(rdiv(x, 40)), ty = int(rdiv(y, 40));
        int ux = int(rdiv(vx, 8)), uy = int(rdiv(vy, 8));
        int keyT = (phaseOf(firstTick) == phaseOf(lastTick)) ? phaseOf(firstTick) : (-1 - firstTick);
        unsigned h = unsigned(tx) * 23981u + unsigned(ty) * 17077u + unsigned(ux) * 1031u +
                     unsigned(uy) * 733u + unsigned(keyT);
        KickCacheEntry& ent = kickCache[(h ^ (h >> 13)) & (kickCache.size() - 1)];
        if (ent.keyT == keyT && ent.x == tx && ent.y == ty && ent.vx == ux && ent.vy == uy) return ent.fatal;
        if (wallSlideCalls >= 75) {
            return cell_of_point(*cf, gi->M(), ex, ey, lastTick) == C_PIT && !hasWall(victim, v2(ex, ey), firstTick);
        }
        ++wallSlideCalls;
        SimBody b;
        b.x = x;
        b.y = y;
        b.vx = vx;
        b.vy = vy;
        b.st = S_STUN;
        b.timer = int(cf->kick_stun);
        for (int t = firstTick; t <= lastTick; ++t) stepBody(b, {}, t);
        bool fatal = isPit(b.pos(), lastTick);
        ent = {tx, ty, ux, uy, keyT, fatal};
        return fatal;
    }

    // --- Dart step matching dart.hpp ---
    Seg stepDart(Dart& d, Vec2 ownerNow, Vec2 ownerPrev, int t, bool* hitWallOut = nullptr) const {
        if (hitWallOut) *hitWallOut = false;
        if (!dart_flying(d.st)) return {};
        i64 spd = dart_step_len(*cf, d);
        i64 x = d.x, y = d.y, st = d.st;
        Vec2 a = dpos(d);
        bool reached = false;
        if (st == D_OUT) {
            spd = imin(spd, d.left);
            d.left -= spd;
            x += rdiv(d.vx * spd, UNIT);
            y += rdiv(d.vy * spd, UNIT);
        } else if (spd > 0) {
            i64 dx = iround(ownerNow.x) - x, dy = iround(ownerNow.y) - y;
            i64 len = ilen(dx, dy);
            if (len <= spd) {
                x = iround(ownerNow.x);
                y = iround(ownerNow.y);
                reached = true;
            } else {
                x += rdiv(dx * spd, len);
                y += rdiv(dy * spd, len);
            }
        }
        i64 hx = x, hy = y;
        bool wallHit = !(st == D_CALL && cf->recall_wall) &&
                       seg_wall(terrainAt(t).map, d.x, d.y, x, y, hx, hy);
        if (wallHit) {
            x = hx;
            y = hy;
            reached = false;
        }
        if (hitWallOut) *hitWallOut = wallHit;
        d.x = x;
        d.y = y;
        ++d.age;
        Vec2 b = dpos(d);
        if (wallHit) {
            d.st = D_GROUND;
            d.vx = d.vy = 0;
            d.left = 0;
            d.age = 0;
        } else if (st == D_OUT && d.left <= 0) {
            d.st = D_BACK;
            d.age = 0;
            d.vx = d.vy = 0;
        } else if (st != D_OUT &&
                   (reached || seg_origin_sq(a - ownerPrev, b - ownerNow) <= double(cf->catch_r * cf->catch_r))) {
            d.st = D_HAND;
            d.age = 0;
        }
        return {a, b, true};
    }

    // --- Initialization & Precomputation ---
    void init(const GameInfo& game) {
        gi = &game;
        cf = &gi->cfg;
        seat = gi->seat;
        n = gi->n;
        hitRad = double(cf->body_r + cf->dart_r);

        kickDisp.resize(size_t(cf->kick_v) + 1);
        for (int v0 = 0; v0 <= cf->kick_v; ++v0) {
            i64 spd = v0, dist = 0;
            for (int j = 0; j < cf->kick_stun && spd > 0; ++j) {
                dist += spd;
                spd = rdiv(spd * cf->kick_keep, 1000);
            }
            kickDisp[size_t(v0)] = dist;
        }
        for (int i = 0; i < 32; ++i) {
            double ang = 2.0 * PI * i / 32.0;
            compass[i] = {std::cos(ang), std::sin(ang)};
        }

        const Map& base = gi->M();
        int nx = base.nx, ny = base.ny, N = nx * ny;
        // Determine final safe zone (permanent cells if any, else latest collapsing wave)
        int permCount = 0;
        int maxW = -1;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int ct = base.at(x, y);
                if (ct != C_FLOOR && ct != C_GRASS) continue;
                int w = base.wave(x, y);
                if (w < 0) ++permCount;
                else if (w > maxW) maxW = w;
            }
        }
        finalSafeWave = (permCount > 0) ? -1 : maxW;
        isNarrowMap = (permCount > 0 && permCount <= 75);

        Vec2 sum{};
        double cnt = 0.0;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int ct = base.at(x, y);
                if ((ct == C_FLOOR || ct == C_GRASS) && base.wave(x, y) == finalSafeWave) {
                    sum = sum + v2(cell_center(x), cell_center(y));
                    cnt += 1.0;
                }
            }
        }
        home = cnt > 0.0 ? sum * (1.0 / cnt) : v2(base.width() / 2, base.height() / 2);

        terrains.resize(size_t(base.nwave) + 1);
        for (int f = 0; f <= base.nwave; ++f) buildPhaseTerrain(f);
        buildEscapeDeadlines();

        lastVisT.fill(-1000);
        contactT.fill(-1000);
        parryStunUntil.fill(-1000);
        clashT.fill(-1000);
        for (int k = 0; k < n; ++k) {
            lastVis[k].x = gi->spx[k];
            lastVis[k].y = gi->spy[k];
            lastVisT[k] = 0;
        }
        threats.reserve(160);
        rushes.reserve(64);
    }

    void buildPhaseTerrain(int f) {
        PhaseTerrain& z = terrains[size_t(f)];
        const Map& base = gi->M();
        int t = f ? int(cf->col_start + (f - 1) * cf->col_every) : 0;
        z.map = live_map(*cf, base, t);
        int nx = base.nx, ny = base.ny, N = nx * ny;
        z.room.resize(N);
        z.pitDist.resize(N);
        z.core.assign(N, 1e5f);
        z.brush.assign(N, 0.0f);
        z.wallNear.assign(N, 0);
        z.usable.assign(N, 0);
        z.wallPrefix.assign((nx + 1) * (ny + 1), 0);

        for (int y = 0; y < ny; ++y) {
            int rowSum = 0;
            for (int x = 0; x < nx; ++x) {
                rowSum += (z.map.at(x, y) == C_WALL);
                z.wallPrefix[(y + 1) * (nx + 1) + (x + 1)] = z.wallPrefix[y * (nx + 1) + (x + 1)] + rowSum;
            }
        }

        using PQNode = std::pair<float, int>;
        std::priority_queue<PQNode, vector<PQNode>, std::greater<PQNode>> pq;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int j = y * nx + x;
                Vec2 p = v2(cell_center(x), cell_center(y));
                int wnear = 0;
                double minObsSq = 3500.0 * 3500.0;
                double minPitSq = 3500.0 * 3500.0;
                for (int dy = -5; dy <= 5; ++dy) {
                    for (int dx = -5; dx <= 5; ++dx) {
                        int ct = z.map.at(x + dx, y + dy);
                        if (ct == C_WALL && std::abs(dx) <= 2 && std::abs(dy) <= 2) wnear = 1;
                        if (ct != C_PIT && ct != C_WALL) continue;
                        double ax = std::max(0.0, std::abs(dx) * double(CELL) - CELL * 0.5);
                        double ay = std::max(0.0, std::abs(dy) * double(CELL) - CELL * 0.5);
                        double d2 = ax * ax + ay * ay;
                        if (d2 < minObsSq) minObsSq = d2;
                        if (ct == C_PIT && d2 < minPitSq) minPitSq = d2;
                    }
                }
                z.wallNear[j] = char(wnear);
                z.room[j] = float(std::sqrt(minObsSq));
                z.pitDist[j] = float(std::sqrt(minPitSq));
                int ct = z.map.at(x, y);
                z.usable[j] = (ct == C_FLOOR || ct == C_GRASS) ? 1 : 0;
                if (!z.usable[j]) continue;
                if (base.wave(x, y) == finalSafeWave) {
                    float prio = float(0.13 * (p - home).len() + 0.34 * std::max(0.0, 1300.0 - double(z.room[j])));
                    z.core[j] = prio;
                    pq.push({prio, j});
                }
            }
        }
        while (!pq.empty()) {
            auto [val, j] = pq.top();
            pq.pop();
            if (val != z.core[j]) continue;
            int x = j % nx, y = j / nx;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if ((!dx && !dy) || !base.inside(x + dx, y + dy)) continue;
                    int k = (y + dy) * nx + (x + dx);
                    if (!z.usable[k]) continue;
                    float stepCost = (dx && dy) ? 707.0f : float(CELL);
                    if (dx && dy && (!z.usable[y * nx + x + dx] || !z.usable[(y + dy) * nx + x])) stepCost += 500.0f;
                    float nv = val + stepCost + (z.room[k] < 300.0f ? 85.0f : 0.0f);
                    if (nv < z.core[k]) {
                        z.core[k] = nv;
                        pq.push({nv, k});
                    }
                }
            }
        }
        for (int j = 0; j < N; ++j) {
            if (z.core[j] > 50000.0f) {
                Vec2 p = v2(cell_center(j % nx), cell_center(j / nx));
                z.core[j] = float((p - home).len() + 700.0);
            }
        }

        z.edges.resize(N);
        double dashDist = double(cf->dash_t * cf->dash_v);
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                int j = y * nx + x;
                if (!z.usable[j]) continue;
                Vec2 from = v2(cell_center(x), cell_center(y));
                if (z.map.at(x, y) == C_GRASS) {
                    int gc = 0;
                    for (int dy = -2; dy <= 2; ++dy)
                        for (int dx = -2; dx <= 2; ++dx)
                            gc += (z.map.at(x + dx, y + dy) == C_GRASS);
                    z.brush[j] = 0.70f + 0.30f * float(gc) / 25.0f;
                }
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if ((!dx && !dy) || !base.inside(x + dx, y + dy)) continue;
                        int q = (y + dy) * nx + (x + dx);
                        if (!z.usable[q]) continue;
                        float cost = (dx && dy ? 1.4142f : 1.0f) * float(CELL) / 1000.0f;
                        if (dx && dy && (!z.usable[y * nx + x + dx] || !z.usable[(y + dy) * nx + x])) cost += 0.30f;
                        if (z.wallNear[q] && circle_hits_wall(z.map, cf->body_r, cell_center(x + dx), cell_center(y + dy)))
                            cost += 0.52f;
                        z.edges[j].push_back({q, cost, false});
                    }
                }
                // Precompute gap-crossing dash edges
                for (int u = 0; u < 32; u += 2) {
                    Vec2 end = from + compass[u] * dashDist;
                    int xx = cell_index(iround(end.x)), yy = cell_index(iround(end.y));
                    if (!base.inside(xx, yy) || !z.usable[yy * nx + xx]) continue;
                    bool crossesPit = false, clear = true;
                    for (int s = 1; s <= 6; ++s) {
                        Vec2 pt = from + compass[u] * (dashDist * s / 6.0);
                        int tx = cell_index(iround(pt.x)), ty = cell_index(iround(pt.y));
                        if (z.map.at(tx, ty) == C_PIT) crossesPit = true;
                        if (circle_hits_wall(z.map, cf->body_r, iround(pt.x), iround(pt.y))) {
                            clear = false;
                            break;
                        }
                    }
                    if (clear && crossesPit) {
                        z.edges[j].push_back({yy * nx + xx, 2.40f, true});
                    }
                }
            }
        }
    }

    // Compute latest departure tick from each cell to reach final safe zone
    void buildEscapeDeadlines() {
        const Map& base = gi->M();
        int nx = base.nx, ny = base.ny, N = nx * ny;
        const int INF_T = 100000;
        escapeWalk.assign(N, -1);
        escapeDash.assign(N, -1);
        const PhaseTerrain& z0 = terrains[0];
        // Reverse adjacency for walking and walking+dashing
        vector<vector<std::pair<int, int>>> revWalk(N), revDash(N);
        for (int u = 0; u < N; ++u) {
            if (!z0.usable[u]) continue;
            for (const auto& e : z0.edges[u]) {
                int dt = e.isDash ? int(cf->dash_pre + cf->dash_t + cf->dash_post + 2)
                                  : int(std::ceil(e.cost * 1000.0 / double(cf->run_v)));
                if (!e.isDash) revWalk[e.to].push_back({u, dt});
                revDash[e.to].push_back({u, dt});
            }
        }
        auto solve = [&](const vector<vector<std::pair<int, int>>>& rev, vector<int>& out) {
            using Node = std::pair<int, int>;
            std::priority_queue<Node> pq;
            for (int i = 0; i < N; ++i) {
                if (!z0.usable[i]) continue;
                int w = base.wave(i % nx, i / nx);
                if (w == finalSafeWave) {
                    out[i] = INF_T;
                    pq.push({INF_T, i});
                }
            }
            while (!pq.empty()) {
                auto [lim, v] = pq.top();
                pq.pop();
                if (lim != out[v]) continue;
                for (auto [u, dt] : rev[v]) {
                    i64 fu = cell_fall_step(*gi, u % nx, u / nx);
                    int cellMax = (fu < 0) ? INF_T : int(fu - 1);
                    int cand = std::min(cellMax, lim - dt);
                    if (cand > out[u]) {
                        out[u] = cand;
                        pq.push({cand, u});
                    }
                }
            }
        };
        solve(revWalk, escapeWalk);
        solve(revDash, escapeDash);
    }

    // --- Grass Fog Tracking ---
    Player estimateHidden(int k, int t) {
        Player p = lastVis[k];
        Vec2 old = ppos(p), myPast = selfAt(t);
        int age = std::max(0, t - lastVisT[k]);
        Vec2 est = old + pvel(p) * double(std::min(4, age));
        const PhaseTerrain& z = terrainAt(t);
        const Map& m = z.map;
        int N = m.nx * m.ny;
        GrassFog& fg = fog[k];
        if (fg.entry != lastVisT[k] || fg.phase != phaseOf(t)) {
            fg.entry = lastVisT[k];
            fg.phase = phaseOf(t);
            fg.reach.assign(N, 1e7f);
            using Node = std::pair<float, int>;
            std::priority_queue<Node, vector<Node>, std::greater<Node>> pq;
            double closest = 1e20;
            for (int i = 0; i < N; ++i) {
                if (m.c[i] == C_GRASS) {
                    Vec2 pt = v2(cell_center(i % m.nx), cell_center(i / m.nx));
                    closest = std::min(closest, (pt - old).len());
                }
            }
            for (int i = 0; i < N; ++i) {
                if (m.c[i] == C_GRASS) {
                    Vec2 pt = v2(cell_center(i % m.nx), cell_center(i / m.nx));
                    double d = (pt - old).len();
                    if (d <= std::max(closest + 180.0, double(cf->run_v) + CELL * 0.72)) {
                        fg.reach[i] = float(d);
                        pq.push({float(d), i});
                    }
                }
            }
            while (!pq.empty()) {
                auto [d, i] = pq.top();
                pq.pop();
                if (d != fg.reach[i]) continue;
                for (const auto& e : z.edges[i]) {
                    if (!e.isDash && m.c[e.to] == C_GRASS) {
                        float nd = d + e.cost * 1000.0f;
                        if (nd < fg.reach[e.to]) {
                            fg.reach[e.to] = nd;
                            pq.push({nd, e.to});
                        }
                    }
                }
            }
        }
        vector<std::pair<Vec2, double>> pts;
        double maxReach = age * double(cf->run_v) + CELL * 0.85;
        double minD = 1e30, bestW = -1.0;
        Vec2 likely = est, danger = est;
        for (int i = 0; i < N; ++i) {
            if (m.c[i] != C_GRASS || fg.reach[i] > maxReach) continue;
            Vec2 q = v2(cell_center(i % m.nx), cell_center(i / m.nx));
            double dist = (q - myPast).len();
            if (dist < cf->see_r - CELL * 0.58) continue;
            double stay = (q - est).len();
            double sigma = 420.0 + std::min(35, age) * 48.0;
            double w = 0.20 + 0.78 * std::exp(-stay / sigma) +
                       0.82 * std::exp(-std::abs(dist - 4200.0) / 2500.0) +
                       0.48 * std::exp(-double(z.core[i]) / 3300.0);
            w *= 0.12 + 0.88 * clamp01((dist - cf->see_r + CELL * 0.65) / double(CELL));
            if (w > bestW) {
                bestW = w;
                likely = q;
            }
            if (dist < minD) {
                minD = dist;
                danger = q;
            }
            pts.push_back({q, w});
        }
        if (pts.empty()) {
            double err = 1e30;
            Vec2 best = est;
            for (int i = 0; i < N; ++i) {
                if (m.c[i] != C_GRASS) continue;
                Vec2 q = v2(cell_center(i % m.nx), cell_center(i / m.nx));
                double v = (q - est).len() + 5.0 * std::max(0.0, double(cf->see_r) - (q - myPast).len());
                if (v < err) {
                    err = v;
                    best = q;
                }
            }
            pts.push_back({best, 1.0});
            likely = danger = best;
        }
        fg.center[0] = likely;
        fg.center[1] = danger;
        for (int j = 2; j < 4; ++j) {
            double bestScore = -1.0;
            fg.center[j] = likely;
            for (auto [q, w] : pts) {
                double d2 = 1e30;
                for (int u = 0; u < j; ++u) d2 = std::min(d2, (q - fg.center[u]).sq());
                if (d2 * w > bestScore) {
                    bestScore = d2 * w;
                    fg.center[j] = q;
                }
            }
        }
        for (int it = 0; it < 3; ++it) {
            array<Vec2, 4> sums{};
            fg.weight.fill(0.0);
            for (auto [q, w] : pts) {
                int idx = 0;
                for (int j = 1; j < 4; ++j)
                    if ((q - fg.center[j]).sq() < (q - fg.center[idx]).sq()) idx = j;
                sums[idx] = sums[idx] + q * w;
                fg.weight[idx] += w;
            }
            for (int i = 0; i < 4; ++i) {
                if (fg.weight[i] > 0.0) {
                    Vec2 mean = sums[i] * (1.0 / fg.weight[i]);
                    double bestD = 1e30;
                    for (auto [q, w] : pts) {
                        double d2 = (q - mean).sq();
                        if (d2 < bestD) {
                            bestD = d2;
                            fg.center[i] = q;
                        }
                    }
                }
            }
        }
        double tot = 0.0;
        for (double w : fg.weight) tot += w;
        if (tot <= 0.0) {
            fg.weight = {1.0, 0.0, 0.0, 0.0};
            tot = 1.0;
        } else {
            for (double& w : fg.weight) w /= tot;
        }
        int bestC = 0;
        for (int j = 1; j < 4; ++j)
            if (fg.weight[j] > fg.weight[bestC]) bestC = j;
        std::swap(fg.center[0], fg.center[bestC]);
        std::swap(fg.weight[0], fg.weight[bestC]);
        fg.spread = 0.0;
        for (auto [q, w] : pts) fg.spread += (q - fg.center[0]).len() * (w / tot);
        p.x = iround(fg.center[0].x);
        p.y = iround(fg.center[0].y);
        p.vx = p.vy = 0;
        p.st = S_FREE;
        p.timer = 0;
        p.expose = 0;
        p.cd = 0;
        return p;
    }

    // --- Enemy Aiming Model ---
    Vec2 priorAimTarget(int pol, int seenT, double travel) const {
        const Player& self = myHist[seenT % HIST].me;
        Vec2 base = ppos(self);
        double lead = (pol == 0) ? 0.0
                    : (pol == 1) ? double(cf->delay)
                    : (pol == 2) ? (double(cf->delay + cf->throw_pre) + 0.5 * travel)
                                 : (double(cf->delay + cf->throw_pre) + travel);
        Vec2 v = pvel(self);
        if (pol == 4 && seenT >= 3) v = (base - selfAt(seenT - 3)) * (1.0 / 3.0);
        if (v.len() > cf->run_v) v = v.unit(double(cf->run_v));
        if (self.st == S_DASH || self.st == S_STUN) {
            SimBody b(self);
            for (int j = 0; j < int(lead + 0.5) && b.st != S_FREE; ++j) predictBodyStep(b, {}, seenT + j);
            return b.pos();
        }
        return base + v * lead;
    }

    Vec2 modeledAimTarget(Vec2 origin, int seenT, double travel) const {
        const SelfHist& own = myHist[seenT % HIST];
        Vec2 start = ppos(own.me);
        Vec2 toward = (origin - start).unit();
        Vec2 drift = pvel(own.me) * (1.0 / double(cf->run_v));
        if (drift.sq() > 1.0) drift = drift.unit();
        Vec2 smooth = (seenT >= 4) ? (start - selfAt(seenT - 4)) * (1.0 / (4.0 * cf->run_v)) : drift;
        if (smooth.sq() > 1.0) smooth = smooth.unit();
        Vec2 goal = (own.dart.st == D_GROUND) ? (dpos(own.dart) - start).unit() : (home - start).unit();
        const array<Vec2, 7> mot = {drift, Vec2{}, smooth, goal, toward, toward.perpL(), toward.perpL() * (-1.0)};
        const array<double, 7> wt = {0.22, 0.18, 0.19, 0.13, 0.12, 0.08, 0.08};
        array<Vec2, 7> pts{};
        Vec2 mean{};
        int steps = std::clamp(int(std::round(cf->delay + cf->throw_pre + travel)), 3, 20);
        for (int m = 0; m < 7; ++m) {
            SimBody b(own.me);
            for (int j = 0; j < steps; ++j) {
                if (b.st == S_FREE && mot[m].sq() < 1e-6 && b.vx == 0 && b.vy == 0) break;
                predictBodyStep(b, mot[m], seenT + j);
            }
            pts[m] = b.pos();
            mean = mean + pts[m] * wt[m];
        }
        double best = -1.0;
        Vec2 res = mean;
        for (int m = -1; m < 7; ++m) {
            Vec2 tgt = (m < 0) ? mean : pts[m];
            Vec2 ax = (tgt - origin).unit();
            double sc = 0.0;
            for (int i = 0; i < 7; ++i) {
                double err = std::abs((pts[i] - origin).dot(ax.perpL()));
                sc += wt[i] * clamp01((hitRad + 320.0 - err) / (hitRad + 180.0));
            }
            if (sc > best) {
                best = sc;
                res = tgt;
            }
        }
        return res;
    }

    void learnEnemyAim(int k, int r, const Player& p) {
        int when = r - int(cf->throw_pre - p.timer);
        EnemyMem& l = mem[k];
        if (p.st != S_THROW || when < 0 || l.lastShot == when) return;
        l.lastShot = when;
        ++l.observedThrows;
        int seenT = std::max(0, when - int(cf->delay));
        Vec2 origin = ppos(p), dir = v2(p.ax, p.ay).unit(), selfP = selfAt(seenT);
        if ((selfP - origin).dot(dir) < 0.0 || (selfP - origin).len() > cf->range + 2200.0) return;
        double travel = (selfP - origin).len() / (0.81 * cf->dart_v);
        array<double, 6> errs{};
        for (int j = 0; j < 5; ++j)
            errs[j] = std::abs((priorAimTarget(j, seenT, travel) - origin).dot(dir.perpL()));
        errs[5] = std::abs((modeledAimTarget(origin, seenT, travel) - origin).dot(dir.perpL()));
        if (*std::min_element(errs.begin(), errs.end()) > 1450.0) return;
        ++l.shots;
        for (int j = 0; j < 6; ++j) {
            double lik = std::exp(-errs[j] / 600.0);
            l.aimSkill[j] = 0.65 * l.aimSkill[j] + 0.35 * lik;
        }
    }

    // --- Episodic Pattern Matcher (Model #11) ---
    Vec2 queryPatternDir(int k, Vec2 curPos, Vec2 refAxis, double dist, double vRad, double vTan, bool armed,
                         bool& found) const {
        const EnemyMem& l = mem[k];
        found = false;
        if (l.epCount < 4) return {};
        Vec2 perp = refAxis.perpL();
        Vec2 accDisp{};
        double wSum = 0.0;
        for (int i = 0; i < l.epCount; ++i) {
            const EpisodeSample& s = l.ep[i];
            if (!s.valid || !s.filled[0] || s.armed != armed) continue;
            double dDist = (dist - s.dist) / 1800.0;
            double dVr = (vRad - s.vRad) / 160.0;
            double dVt = (vTan - s.vTan) / 160.0;
            double d2 = dDist * dDist + 1.2 * dVr * dVr + 1.4 * dVt * dVt;
            if (d2 > 4.5) continue;
            double w = std::exp(-d2 * 1.1);
            // Weight more recent episodes slightly higher
            int age = std::max(0, now - lag - s.t);
            w *= 0.4 + 0.6 * std::exp(-age / 140.0);
            // Average 4-step and 8-step local displacement if available
            Vec2 loc = s.filled[1] ? (s.dispLocal[0] * 0.55 + s.dispLocal[1] * 0.225) : s.dispLocal[0];
            accDisp = accDisp + loc * w;
            wSum += w;
        }
        if (wSum < 0.25) return {};
        Vec2 meanLocal = accDisp * (1.0 / wSum);
        Vec2 world = refAxis * meanLocal.x + perp * meanLocal.y;
        double l2 = world.len();
        if (l2 < 120.0) {
            found = true;
            return {0.0, 0.0};
        }
        found = true;
        return world * (1.0 / std::max(l2, 4.0 * cf->run_v));
    }

    // --- Track All Other Players ---
    void trackAgents() {
        const int r = now - lag;
        aliveEnemies = 0;
        nearestDist = 1e9;
        focus = -1;
        double bestFocusCost = 1e30;

        for (int k = 0; k < n; ++k) {
            TrackedAgent& ag = agents[k];
            ag.active = (k != seat && obs->p[k].alive);
            ag.enemy = (k != seat && !is_mate(*gi, k));
            if (!ag.active) continue;

            if (obs->p[k].vis) {
                ag.obsP = obs->p[k];
                lastVis[k] = ag.obsP;
                lastVisT[k] = r;
            } else {
                ag.obsP = estimateHidden(k, r);
            }
            ag.conf = obs->p[k].vis ? 1.0 : 0.93 / (1.0 + fog[k].spread / 3600.0);
            ag.hand = (obs->d[k].st == D_HAND && ag.obsP.st != S_THROW);
            ag.ready = ag.hand ? -lag : 100;
            if (obs->d[k].st == D_GROUND) {
                double need = (ppos(ag.obsP) - dpos(obs->d[k])).len() - double(cf->pick_r);
                ag.ready = int(std::ceil(std::max(0.0, need) / double(cf->run_v))) - lag;
                if (need > 3800.0) ag.ready = 100;
            }

            Player& p = ag.obsP;
            EnemyMem& l = mem[k];
            if (obs->p[k].vis) {
                learnEnemyAim(k, r, p);
                if (p.st == S_FREE && ag.hand && (ppos(p) - selfAt(r)).len() < cf->range + 800.0)
                    ++l.freeNearTicks;
                if ((p.st == S_SLASH || p.st == S_SLASHED) && r - l.lastParry > cf->slash_post + cf->slash_pre) {
                    const Dart& ours = myHist[r % HIST].dart;
                    if (dart_flying(ours.st) && (dpos(ours) - ppos(p)).len() < cf->slash_reach + 2 * cf->dart_v) {
                        ++l.parries;
                        l.lastParry = r;
                    }
                }
            }

            // Nearest opponent from enemy k's perspective
            Vec2 tgtPos = here;
            for (int j = 0; j < n; ++j) {
                if (j != seat && j != k && gi->team[j] != gi->team[k] && obs->p[j].alive && obs->p[j].vis) {
                    if ((ppos(obs->p[j]) - ppos(p)).sq() < (tgtPos - ppos(p)).sq()) tgtPos = ppos(obs->p[j]);
                }
            }

            Vec2 v = pvel(p);
            Vec2 carry = v * (1.0 / double(cf->run_v));
            if (carry.sq() > 1.0) carry = carry.unit();
            if ((p.st == S_THROW || p.st == S_THROWN) && v.sq() > 100.0) carry = v.unit();
            if (p.st == S_DASH) carry = v2(p.ax, p.ay).unit();
            Vec2 chase = (tgtPos - ppos(p)).unit();
            Vec2 side = chase.perpL();
            Vec2 itemDir = (obs->d[k].st == D_GROUND) ? (dpos(obs->d[k]) - ppos(p)).unit() : chase;
            bool still = (v.sq() < 1600.0);

            Vec2 smooth = carry;
            if (r >= 4 && l.rec[(r - 4) % HIST].time == r - 4) {
                smooth = (ppos(p) - l.rec[(r - 4) % HIST].loc) * (1.0 / (4.0 * cf->run_v));
                if (smooth.sq() > 1.0) smooth = smooth.unit();
            }

            // Core escape direction via terrain core gradient
            Vec2 coreDir = (home - ppos(p)).unit();
            {
                const PhaseTerrain& z = terrainAt(r);
                int cx = std::clamp(int(fdiv(p.x, CELL)), 0, z.map.nx - 1);
                int cy = std::clamp(int(fdiv(p.y, CELL)), 0, z.map.ny - 1);
                float bestC = z.core[z.idx(cx, cy)];
                int bx = cx, by = cy;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx2 = cx + dx, ny2 = cy + dy;
                        if (!z.map.inside(nx2, ny2) || !z.usable[z.idx(nx2, ny2)]) continue;
                        if (z.core[z.idx(nx2, ny2)] < bestC) {
                            bestC = z.core[z.idx(nx2, ny2)];
                            bx = nx2;
                            by = ny2;
                        }
                    }
                }
                if (bx != cx || by != cy) coreDir = (v2(cell_center(bx), cell_center(by)) - ppos(p)).unit();
            }

            // Update episodic pattern buffer & query pattern model
            double curDistToTgt = (tgtPos - ppos(p)).len();
            double vRad = v.dot(chase), vTan = v.dot(side);
            if (obs->p[k].vis) {
                for (int i = 0; i < l.epCount; ++i) {
                    EpisodeSample& s = l.ep[i];
                    if (!s.valid) continue;
                    int dt = r - s.t;
                    int slot = (dt == 4) ? 0 : (dt == 8) ? 1 : (dt == 12) ? 2 : -1;
                    if (slot >= 0 && !s.filled[slot]) {
                        Vec2 d = ppos(p) - s.pos;
                        s.dispLocal[slot] = {d.dot(s.refAxis), d.dot(s.refAxis.perpL())};
                        s.filled[slot] = true;
                    }
                }
                if (p.st == S_FREE) {
                    EpisodeSample& ns = l.ep[l.epHead];
                    ns = EpisodeSample{};
                    ns.t = r;
                    ns.pos = ppos(p);
                    ns.refAxis = chase;
                    ns.dist = curDistToTgt;
                    ns.vRad = vRad;
                    ns.vTan = vTan;
                    ns.armed = ag.hand;
                    ns.valid = true;
                    l.epHead = (l.epHead + 1) % EP_CAP;
                    if (l.epCount < EP_CAP) ++l.epCount;
                }
            }
            bool hasPat = false;
            Vec2 patDir = queryPatternDir(k, ppos(p), chase, curDistToTgt, vRad, vTan, ag.hand, hasPat);
            if (!hasPat) patDir = smooth;

            array<Vec2, NMODELS> dirs = {
                carry,                          // 0: carry velocity
                Vec2{},                         // 1: stop
                chase,                          // 2: approach
                side,                           // 3: strafe L
                side * (-1.0),                  // 4: strafe R
                chase * (-1.0),                 // 5: retreat
                itemDir,                        // 6: dart pickup
                (carry + chase * 0.6).unit(),   // 7: blend carry + chase
                smooth,                         // 8: 4-step smoothed vel
                coreDir,                        // 9: safe core gradient
                chase,                          // 10: dash rush
                patDir,                         // 11: episodic pattern match
                smooth                          // 12: mirror_smart reactive opponent
            };
            array<double, NMODELS> wt = {0.20, 0.105, 0.085, 0.052, 0.052, 0.042, 0.042, 0.062, 0.135, 0.060, 0.038, 0.062, 0.065};
            if (!hasPat) {
                wt[11] = 0.015;
                wt[8] += 0.047;
            }
            if (still) {
                wt[0] = 0.13;
                wt[1] = 0.21;
            }
            if (obs->d[k].st == D_GROUND) {
                wt[6] += 0.23;
                wt[0] *= 0.75;
                wt[2] *= 0.5;
            }

            const int evalTimes[3] = {4, 8, 12};
            int ctx = (p.st == S_DASH || p.st == S_STUN) ? 4
                    : ag.hand ? (((here - ppos(p)).len() > 7700.0) ? 0 : 1)
                    : (obs->d[k].st == D_GROUND ? 3 : 2);

            ForecastEntry& fc = l.rec[r % HIST];
            if (obs->p[k].vis && fc.time != r) {
                for (int u = 0; u < 3; ++u) {
                    if (r < evalTimes[u]) continue;
                    const ForecastEntry& old = l.rec[(r - evalTimes[u]) % HIST];
                    if (old.time != r - evalTimes[u]) continue;
                    for (int m = 0; m < NMODELS; ++m) {
                        double sc = std::exp(-(old.pred[m][u] - ppos(p)).len() / (380.0 + evalTimes[u] * 46.0));
                        double& q = l.success[old.ctx][m];
                        q += 0.042 * (sc - q);
                    }
                }
                fc.time = r;
                fc.ctx = ctx;
                fc.loc = ppos(p);
            }

            for (int m = 0; m < NMODELS; ++m) wt[m] *= std::exp(4.8 * l.success[ctx][m]);
            if (!obs->p[k].vis) {
                array<double, 4> grp{};
                for (int m = 0; m < NMODELS; ++m) grp[m % 4] += wt[m];
                for (int m = 0; m < NMODELS; ++m)
                    if (grp[m % 4] > 1e-12) wt[m] *= fog[k].weight[m % 4] / grp[m % 4];
            }
            double wsum = 0.0;
            for (double w : wt) wsum += w;
            for (int m = 0; m < NMODELS; ++m) {
                MotionHyp& mh = ag.hyp[m];
                mh.w = wt[m] / wsum;
                SimBody b(p);
                if (!obs->p[k].vis) {
                    Vec2 q = fog[k].center[m % 4];
                    b.x = iround(q.x);
                    b.y = iround(q.y);
                }
                mh.hist[0] = b;
                for (int j = 0; j < lag + FUTURE; ++j) {
                    if (j == lag) mh.b[0] = b;
                    Vec2 intent = dirs[m];
                    if (m != 0 && m != 1 && m != 11 && m != 12 && j < 2 && !still) intent = carry;
                    if (m == 6 && obs->d[k].st == D_GROUND) intent = (dpos(obs->d[k]) - b.pos()).unit();
                    if (m == 12) {
                        // Mirror-smart reactive opponent: dodges our visible flying dart, grabs dart, escapes collapse
                        int tSim = r + j;
                        int tSeen = std::clamp(tSim - int(cf->delay), 0, now);
                        const SelfHist& sh = myHist[tSeen % HIST];
                        bool dodged = false;
                        if (dart_flying(sh.dart.st)) {
                            Vec2 dp = dpos(sh.dart);
                            Vec2 dv = (sh.dart.st == D_OUT) ? v2(sh.dart.vx, sh.dart.vy).unit()
                                                            : (ppos(sh.me) - dp).unit();
                            Vec2 rel = b.pos() - dp;
                            double along = rel.dot(dv);
                            double perp = rel.dot(dv.perpL());
                            if (along > -400.0 && along < cf->range + 600.0 && std::abs(perp) < hitRad + 950.0) {
                                Vec2 pL = dv.perpL();
                                Vec2 opt1 = b.pos() + pL * 750.0, opt2 = b.pos() - pL * 750.0;
                                const PhaseTerrain& tz = terrainAt(tSim);
                                double s1 = isPit(opt1, tSim + 3) ? -1000.0 : tz.sample(tz.room, opt1) + (perp >= 0.0 ? 220.0 : 0.0);
                                double s2 = isPit(opt2, tSim + 3) ? -1000.0 : tz.sample(tz.room, opt2) + (perp < 0.0 ? 220.0 : 0.0);
                                intent = (s1 >= s2) ? pL : (pL * (-1.0));
                                dodged = true;
                            }
                        }
                        if (!dodged) {
                            int gx = std::clamp(cell_index(b.x), 0, gi->M().nx - 1);
                            int gy = std::clamp(cell_index(b.y), 0, gi->M().ny - 1);
                            i64 fall = cell_fall_step(*gi, gx, gy);
                            if (fall >= 0 && fall - tSim < 38) {
                                intent = coreDir;
                            } else if (obs->d[k].st == D_GROUND && (dpos(obs->d[k]) - b.pos()).len() > cf->pick_r) {
                                Vec2 toD = (dpos(obs->d[k]) - b.pos()).unit();
                                if (hasWall(b.pos(), dpos(obs->d[k]), tSim)) {
                                    Vec2 tL = toD.perpL();
                                    Vec2 p1 = b.pos() + tL * 600.0, p2 = b.pos() - tL * 600.0;
                                    intent = (!hasWall(p1, dpos(obs->d[k]), tSim) && !isPit(p1, tSim)) ? tL : (tL * (-1.0));
                                } else {
                                    intent = toD;
                                }
                            } else if (ag.hand && sh.dart.st != D_HAND && (ppos(sh.me) - b.pos()).len() > 2600.0) {
                                intent = (ppos(sh.me) - b.pos()).unit();
                            } else if (!ag.hand && sh.dart.st == D_HAND && (ppos(sh.me) - b.pos()).len() < 4600.0) {
                                intent = (b.pos() - ppos(sh.me)).unit();
                            } else {
                                intent = (j < 2 && !still) ? carry : smooth;
                            }
                        }
                    }
                    if (m == 10 && j == 0 && p.st == S_FREE && p.cd == 0 && curDistToTgt < 6300.0) {
                        applyAction(b, A_DASH, ag.hand ? chase : itemDir, ag.hand);
                    }
                    if ((m == 10 || m == 2) && p.st == S_DASH && b.st == S_DASH &&
                        b.timer <= cf->dash_post + cf->dash_t - 1 && b.timer > cf->dash_post &&
                        (b.pos() + b.vel() - tgtPos).len() < cf->slash_reach) {
                        applyAction(b, A_MELEE, chase, ag.hand);
                    }
                    predictBodyStep(b, intent, r + j);
                    if (obs->p[k].vis) {
                        for (int u = 0; u < 3; ++u)
                            if (j + 1 == evalTimes[u]) fc.pred[m][u] = b.pos();
                    }
                    if (j < lag) mh.hist[j + 1] = b;
                    if (j >= lag) mh.b[j - lag + 1] = b;
                }
            }

            ag.dist = (ag.hyp[0].b[0].pos() - here).len();
            ag.occupied = (tgtPos - here).sq() > 500.0 * 500.0
                        ? clamp01((ag.dist - (ppos(p) - tgtPos).len() + 350.0) / 3500.0)
                        : 0.0;
            if (ag.enemy) {
                ++aliveEnemies;
                nearestDist = std::min(nearestDist, ag.dist);
                double cost = ag.dist + 1000.0 * (1.0 - ag.conf) +
                              (hasWall(here, ag.hyp[0].b[0].pos(), now) ? 1300.0 : 0.0);
                // In 4P FFA, slightly prioritize vulnerable (unarmed/stunned/distracted) targets within strike range
                if (n == 4 && ag.dist < 6500.0 && (ag.ready > 5 || p.st == S_STUN || ag.occupied > 0.35))
                    cost -= 750.0;
                if (cost < bestFocusCost) {
                    bestFocusCost = cost;
                    focus = k;
                }
            }
        }
    }

    const SimBody& predOf(int k, int dt, int m = 0) const {
        return dt < 0 ? agents[k].hyp[m].hist[std::max(0, lag + dt)]
                      : agents[k].hyp[m].b[std::min(FUTURE, dt)];
    }

    // --- Zero-Delay Inference: Body Push + Own Dart Parry/Clash Detection ---
    void zeroDelayInference() {
        if (now <= 0) return;
        const SelfHist& prev = myHist[(now - 1) % HIST];
        const Action& pa = prev.act;

        // 1. Body-push contact detection
        {
            SimBody solo(prev.me);
            if (solo.st == S_RECALL && (pa.mx || pa.my || (pa.act != A_RECALL && pa.act != A_NONE))) {
                solo.st = S_FREE;
                solo.timer = 0;
            }
            if (pa.act) applyAction(solo, int(pa.act), v2(pa.ax, pa.ay), prev.dart.st == D_HAND);
            Vec2 mot = v2(pa.mx, pa.my) * 0.001;
            if (mot.sq() > 1.0) mot = mot.unit();
            stepBody(solo, mot, now - 1);
            Vec2 push = here - solo.pos();
            double plen = push.len();
            if (plen > 12.0 && plen < cf->body_r + 36.0 &&
                !circle_hits_wall(terrainAt(now - 1).map, cf->body_r + 34, iround(here.x), iround(here.y))) {
                Vec2 other = here - push.unit(2.0 * cf->body_r);
                int owner = -1;
                double d1 = 1e30, d2 = 1e30;
                for (int k = 0; k < n; ++k) {
                    if (!agents[k].active) continue;
                    double nm = 1e30;
                    for (const MotionHyp& h : agents[k].hyp) nm = std::min(nm, (h.b[0].pos() - other).sq());
                    if (nm < d1) {
                        d2 = d1;
                        d1 = nm;
                        owner = k;
                    } else {
                        d2 = std::min(d2, nm);
                    }
                }
                if (owner >= 0 && d1 < 3450.0 * 3450.0 && (d2 > 2400.0 * 2400.0 || d1 < 0.18 * d2)) {
                    contactT[owner] = now;
                    contactPos[owner] = other;
                }
            }
        }

        // 2. Own dart unexpected drop -> Parry or Clash (ZERO DELAY!)
        if (dart_flying(prev.dart.st) && obs->my_dart().st == D_GROUND) {
            Dart simD = prev.dart;
            bool wallHit = false;
            stepDart(simD, here, ppos(prev.me), now - 1, &wallHit);
            Vec2 curD = dpos(obs->my_dart());
            if (!wallHit) {
                bool droppedInPlace = (obs->my_dart().x == prev.dart.x && obs->my_dart().y == prev.dart.y);
                bool wasHanging = (prev.dart.st == D_BACK && prev.dart.age < cf->dart_hang);
                if (droppedInPlace && !wasHanging && cf->block) {
                    // Parried by an armed enemy at tick now-1! They are now in S_SLASHED for slash_post ticks!
                    int who = -1;
                    double bestD = 1e30, secD = 1e30;
                    for (int k = 0; k < n; ++k) {
                        if (!agents[k].active || !agents[k].enemy) continue;
                        if (agents[k].ready > 1) continue;
                        double d = (predOf(k, 0).pos() - curD).len();
                        if (d < bestD) {
                            secD = bestD;
                            bestD = d;
                            who = k;
                        } else {
                            secD = std::min(secD, d);
                        }
                    }
                    if (who >= 0 && bestD < cf->slash_reach + 1400.0 && (n == 2 || secD > cf->slash_reach + 900.0)) {
                        parryStunUntil[who] = now + int(cf->slash_post);
                        Vec2 ep = predOf(who, 0).pos();
                        double dd = (ep - curD).len();
                        if (dd > cf->slash_reach) ep = curD + (ep - curD).unit(double(cf->slash_reach - 100));
                        parryPos[who] = ep;
                        ++mem[who].parries;
                        mem[who].lastParry = now - 1;
                    }
                } else if (cf->clash) {
                    // Clashed mid-flight with an enemy flying dart!
                    int who = -1;
                    double bestD = 1e30;
                    for (int k = 0; k < n; ++k) {
                        if (!agents[k].active) continue;
                        if (obs->d[k].st == D_GROUND || obs->d[k].st == D_GONE) continue;
                        double d = (predOf(k, 0).pos() - curD).len();
                        if (d < cf->range + 2200.0 && d < bestD) {
                            bestD = d;
                            who = k;
                        }
                    }
                    if (who >= 0) {
                        clashT[who] = now - 1;
                        clashPos[who] = curD;
                    }
                }
            }
        }

        // Apply active zero-delay overrides to motion hypotheses
        for (int k = 0; k < n; ++k) {
            TrackedAgent& ag = agents[k];
            if (!ag.active) continue;
            // Apply parry stun lock override (enemy is frozen in S_SLASHED!)
            if (parryStunUntil[k] > now && now - (parryStunUntil[k] - int(cf->slash_post)) <= lag) {
                int rem = parryStunUntil[k] - now;
                for (MotionHyp& mh : ag.hyp) {
                    SimBody b = mh.b[0];
                    b.x = iround(parryPos[k].x);
                    b.y = iround(parryPos[k].y);
                    b.vx = b.vy = 0;
                    b.st = S_SLASHED;
                    b.timer = rem;
                    mh.b[0] = b;
                    for (int j = 0; j < FUTURE; ++j) {
                        Vec2 intent = (j >= rem) ? (mh.b[j + 1].vel() * (1.0 / double(cf->run_v))) : Vec2{};
                        if (intent.sq() > 1.0) intent = intent.unit();
                        predictBodyStep(b, intent, now + j);
                        mh.b[j + 1] = b;
                    }
                }
                ag.dist = (ag.hyp[0].b[0].pos() - here).len();
                ag.conf = 1.0;
                continue;
            }
            // Apply contact body-push override
            int cage = now - contactT[k];
            if (cage >= 0 && cage < lag) {
                for (MotionHyp& mh : ag.hyp) {
                    SimBody base = cage ? mh.hist[lag - cage] : mh.b[0];
                    base.x = iround(contactPos[k].x);
                    base.y = iround(contactPos[k].y);
                    for (int j = -cage; j < FUTURE; ++j) {
                        SimBody& cur = (j < 0) ? mh.hist[lag + j] : mh.b[j];
                        const SimBody& nxt = (j + 1 < 0) ? mh.hist[lag + j + 1] : mh.b[j + 1];
                        Vec2 intent = nxt.vel() * (1.0 / double(cf->run_v));
                        if (intent.sq() > 1.0) intent = intent.unit();
                        cur = base;
                        predictBodyStep(base, intent, now + j);
                    }
                    mh.b[FUTURE] = base;
                }
                ag.dist = (ag.hyp[0].b[0].pos() - here).len();
                ag.conf = 1.0;
                if (ag.enemy && (focus < 0 || ag.dist < nearestDist + 300.0)) {
                    nearestDist = ag.dist;
                    focus = k;
                }
            }
        }
    }

    // --- Known & Hypothetical Threats ---
    void addKnownDart(int k, int modelIdx, double weight) {
        Dart d = obs->d[k];
        const Player& p = obs->p[k];
        if (!dart_flying(d.st) && p.st != S_THROW && p.st != S_RECALL) return;
        ThreatArc th;
        th.known = true;
        th.weight = weight;
        th.owner = k;
        th.returning = (d.st == D_BACK || d.st == D_CALL || d.st == D_RISE);
        bool any = false;
        for (int j = -lag; j < HORIZON; ++j) {
            Vec2 a, b;
            if (agents[k].active) {
                a = predOf(k, j, modelIdx).pos();
                b = predOf(k, j + 1, modelIdx).pos();
            } else {
                a = b = ppos(p);
            }
            if (j + lag + 1 == p.timer && p.st == S_THROW && d.st == D_HAND) {
                d.st = D_OUT;
                d.left = cf->range;
                d.age = 0;
                d.x = iround(b.x);
                d.y = iround(b.y);
                d.vx = p.ax;
                d.vy = p.ay;
                continue;
            }
            if (j + lag + 1 == p.timer && p.st == S_RECALL && d.st == D_RISE) {
                d.st = D_CALL;
                d.age = 0;
            }
            Seg s = stepDart(d, b, a, now + j);
            if (s.on && d.st == D_HAND) agents[k].ready = std::min(agents[k].ready, j + 1);
            // Prune if our zero-delay history shows we blocked or clashed this dart!
            if (j < 0 && s.on) {
                const SelfHist& old = myHist[(now + j) % HIST];
                const SelfHist& nxt = myHist[(now + j + 1) % HIST];
                if (old.me.st == S_SLASH && old.me.timer == 1 && cf->block) {
                    Vec2 del = s.a - ppos(nxt.me);
                    if (del.len() <= cf->slash_reach &&
                        del.dot(v2(old.me.ax, old.me.ay)) >= cf->block_cos * del.len() &&
                        !hasWall(ppos(nxt.me), s.a, now + j)) {
                        int pickT = int(std::ceil(std::max(0.0, (b - s.a).len() - cf->pick_r - 200.0) / double(cf->run_v)));
                        agents[k].ready = std::min(agents[k].ready, j + 1 + pickT);
                        return;
                    }
                }
                if (dart_flying(old.dart.st) && nxt.dart.st == D_GROUND &&
                    (dpos(nxt.dart) - s.b).len() < cf->dart_v + 2 * cf->dart_r) {
                    int pickT = int(std::ceil(std::max(0.0, (b - dpos(nxt.dart)).len() - cf->pick_r - 300.0) / double(cf->run_v)));
                    agents[k].ready = std::min(agents[k].ready, j + 1 + pickT);
                    return;
                }
                if (clashT[k] == now + j && (clashPos[k] - s.b).len() < cf->dart_v + 2 * cf->dart_r) {
                    int pickT = int(std::ceil(std::max(0.0, (b - clashPos[k]).len() - cf->pick_r - 300.0) / double(cf->run_v)));
                    agents[k].ready = std::min(agents[k].ready, j + 1 + pickT);
                    return;
                }
            }
            if (j >= 0 && s.on) {
                th.seg[j] = s;
                any = true;
            }
        }
        if (any) threats.push_back(th);
    }

    bool hiddenFrom(int k, int t) const {
        int ct = std::clamp(t, 0, now);
        const SelfHist& sh = myHist[ct % HIST];
        if (sh.me.expose > 0 || dart_flying(sh.dart.st)) return false;
        return cell_of_point(*cf, gi->M(), sh.me.x, sh.me.y, ct) == C_GRASS &&
               (ppos(sh.me) - predOf(k, std::clamp(ct - now, -lag, FUTURE)).pos()).len() > cf->see_r;
    }

    void addPhantomDarts(int k) {
        const TrackedAgent& ag = agents[k];
        if (ag.ready >= HORIZON - 3 || !ag.enemy || ag.dist > cf->range + 3800.0) return;
        int start = std::max(ag.ready, -lag);
        if (ag.obsP.st != S_FREE) start = std::max(start, int(ag.obsP.timer) - lag);
        if (parryStunUntil[k] > now) start = std::max(start, parryStunUntil[k] - now);
        if (start >= HORIZON - 3) return;

        double interest = 1.0;
        for (int q = 0; q < n; ++q) {
            if (q != k && q != seat && agents[q].active && gi->team[q] != gi->team[k]) {
                double d = (predOf(q, 0).pos() - predOf(k, 0).pos()).len();
                if (d < ag.dist - 700.0) interest = std::min(interest, 0.46);
            }
        }
        // Subtle adaptation to enemy throw rate
        double tempoScale = 1.0;
        if (mem[k].freeNearTicks >= 16) {
            double rate = double(mem[k].observedThrows) / double(mem[k].freeNearTicks);
            tempoScale = std::clamp(0.75 + rate * 4.5, 0.78, 1.38);
        }

        const int shots[4] = {start, start + 2, start + 5, start + 9};
        const array<double, 6> prior = {0.19, 0.12, 0.14, 0.15, 0.12, 0.28};
        array<double, 6> aw{};
        double totW = 0.0;
        for (int a = 0; a < 6; ++a) {
            aw[a] = prior[a] * std::exp(5.5 * mem[k].aimSkill[a]);
            totW += aw[a];
        }
        int mCount = obs->p[k].vis ? 1 : (n > 4 ? 2 : 4);
        for (int u = 0; u < 4; ++u) {
            int at = shots[u];
            if (at + cf->throw_pre >= HORIZON) continue;
            int seenT = std::clamp(now + at - int(cf->delay), 0, now);
            Vec2 selfP = selfAt(seenT);
            bool hid = hiddenFrom(k, seenT);
            for (int m = 0; m < mCount; ++m) {
                double place = obs->p[k].vis ? 1.0 : fog[k].weight[m];
                if (place < 0.055) continue;
                Vec2 origin = predOf(k, at, m).pos();
                double dist = (selfP - origin).len();
                if (dist > cf->range + 2400.0) continue;
                double travel = dist / (0.81 * cf->dart_v);
                array<Vec2, 6> dirs{};
                array<double, 6> mass{};
                int cnt = 0;
                for (int a = 0; a < 6; ++a) {
                    Vec2 tgt = (a == 5 && n <= 4 && (m == 0 || place > 0.25))
                             ? modeledAimTarget(origin, seenT, travel)
                             : priorAimTarget(std::min(a, 4), seenT, travel);
                    Vec2 dir = (tgt - origin).unit();
                    int idx = 0;
                    while (idx < cnt && dirs[idx].dot(dir) < 0.9987) ++idx;
                    if (idx == cnt) dirs[cnt++] = dir;
                    mass[idx] += aw[a] / totW;
                }
                double timeWt = (u == 0 ? 0.34 : u == 1 ? 0.26 : u == 2 ? 0.23 : 0.17);
                for (int a = 0; a < cnt; ++a) {
                    Vec2 dir = dirs[a] * 1000.0;
                    Vec2 relPos = origin + predOf(k, at, m).vel() * (0.40 * cf->throw_pre);
                    Dart d;
                    d.st = D_OUT;
                    d.x = iround(relPos.x);
                    d.y = iround(relPos.y);
                    d.vx = iround(dir.x);
                    d.vy = iround(dir.y);
                    d.left = cf->range;
                    ThreatArc th;
                    th.owner = k;
                    th.signal = at + int(cf->delay) + 1;
                    th.weight = interest * tempoScale * place * (hid ? 0.14 : 1.0) * timeWt * mass[a];
                    bool any = false;
                    for (int j = at + int(cf->throw_pre); j < HORIZON && d.st == D_OUT; ++j) {
                        Seg s = stepDart(d, origin, origin, now + j);
                        double reach = double(cf->run_v) * (j + 1) +
                                       double(cf->dash_t * (cf->dash_v - cf->run_v)) + hitRad + 600.0;
                        if (j >= 0 && seg_origin_sq(s.a - here, s.b - here) < reach * reach) {
                            th.seg[j] = s;
                            any = true;
                        }
                    }
                    if (any) threats.push_back(th);
                }
            }
        }
    }

    void addCrossfire(int k) {
        const TrackedAgent& sh = agents[k];
        if (n != 4 || !sh.active || sh.ready >= 6 || sh.occupied < 0.15) return;
        int first = std::max(-lag, sh.ready);
        if (sh.obsP.st != S_FREE) first = std::max(first, int(sh.obsP.timer) - lag);
        for (int q = 0; q < n; ++q) {
            if (q == k || q == seat || !agents[q].active || gi->team[q] == gi->team[k]) continue;
            for (int at : {first, first + 3, first + 6}) {
                if (at + cf->throw_pre >= HORIZON) continue;
                Vec2 origin = predOf(k, at).pos(), tgt = predOf(q, at + 3).pos();
                Vec2 v = tgt - origin;
                if (v.len() > cf->range + 1300.0 || (here - origin).dot(v) < 0.0 ||
                    std::abs((here - origin).dot(v.unit().perpL())) > 3400.0)
                    continue;
                Vec2 dir = v.unit(1000.0);
                Dart d;
                d.st = D_OUT;
                d.x = iround(origin.x);
                d.y = iround(origin.y);
                d.vx = iround(dir.x);
                d.vy = iround(dir.y);
                d.left = cf->range;
                ThreatArc th;
                th.owner = k;
                th.signal = at + int(cf->delay) + 1;
                th.weight = 0.20 * sh.occupied;
                bool any = false;
                for (int j = at + int(cf->throw_pre); j < HORIZON && d.st == D_OUT; ++j) {
                    Seg s = stepDart(d, origin, origin, now + j);
                    if (j >= 0) {
                        th.seg[j] = s;
                        any = true;
                    }
                }
                if (any) threats.push_back(th);
            }
        }
    }

    void addRushThreats(int k) {
        const TrackedAgent& ag = agents[k];
        if (!ag.active || !ag.enemy || ag.dist > 7600.0) return;
        const Player& p = ag.obsP;
        int pre = int(cf->dash_pre), trav = int(cf->dash_t);
        int tot = int(cf->dash_pre + cf->dash_t + cf->dash_post);
        bool knownDash = (p.st == S_DASH);
        for (int seed = 0; seed < (knownDash ? 1 : 3); ++seed) {
            int at = knownDash ? (-lag - (tot - int(p.timer))) : (-lag + int(p.cd) + seed * 4);
            if (!knownDash && p.st != S_FREE) at = std::max(at, int(p.timer) - lag);
            if (!knownDash && parryStunUntil[k] > now) at = std::max(at, parryStunUntil[k] - now);
            if (at + pre + 3 >= HORIZON) continue;
            int seenT = std::clamp(now + at - int(cf->delay), 0, now);
            Vec2 origin = knownDash ? ppos(p) : predOf(k, at).pos();
            if (knownDash) {
                int moved = std::clamp(tot - int(p.timer) - pre, 0, trav);
                origin = origin - v2(p.ax, p.ay) * (double(moved * cf->dash_v) / 1000.0);
            }
            if (!knownDash && (origin - selfAt(seenT)).len() > 5700.0) continue;
            for (int m = 0; m < (knownDash ? 1 : 2); ++m) {
                Vec2 d = knownDash
                       ? v2(p.ax, p.ay).unit()
                       : (selfAt(seenT) + pvel(myHist[seenT % HIST].me) * (m ? 5.0 : 0.0) - origin).unit();
                for (int mv = 1; mv < trav; ++mv) {
                    int hit = at + pre + mv + int(cf->slash_pre) - 1;
                    if (hit < 0 || hit >= HORIZON) continue;
                    // Exact dash-cancel slide: mv steps of dash_v + (500 + 250) = 750 = 1 dash_v!
                    Vec2 pt = origin + d * double((mv + 1) * cf->dash_v);
                    if (isPit(pt, now + hit) || hasWall(origin, pt, now + hit)) continue;
                    int sightT = std::clamp(now + hit - int(cf->slash_pre) - int(cf->delay) + 1, 0, now);
                    Vec2 aim = (selfAt(sightT) - pt).unit();
                    double w = knownDash ? 1.0 : ((m ? 0.38 : 0.62) * (seed ? 0.32 : 0.36));
                    if (!knownDash && hiddenFrom(k, seenT)) w *= 0.28;
                    rushes.push_back({pt, aim, d, w, k, hit});
                }
            }
        }
    }

    // --- Strategic Potential Field ---
    void updateStratField() {
        int ph = phaseOf(now);
        int ds = int(obs->my_dart().st);
        if (focus >= 0 && hasWall(here, predOf(focus, 0).pos(), now))
            wallBlockedTicks = std::min(100, wallBlockedTicks + 1);
        else
            wallBlockedTicks = std::max(0, wallBlockedTicks - 6);
        flank = clamp01((wallBlockedTicks - 24.0) / 40.0);

        if (stratPhase == ph && stratDartSt == ds && now - stratTime < 6) return;
        stratPhase = ph;
        stratDartSt = ds;
        stratTime = now;

        const PhaseTerrain& z = terrains[size_t(ph)];
        int nx = z.map.nx, ny = z.map.ny, N = nx * ny;
        stratField.assign(N, -100.0f);
        using PQNode = std::pair<float, int>;
        std::priority_queue<PQNode> pq;
        bool hand = (ds == D_HAND);
        double late = clamp01((now - cf->col_start + 75.0) / 110.0);
        double coreMult = isNarrowMap ? 1.35 : 1.0;

        for (int i = 0; i < N; ++i) {
            if (!z.usable[i]) continue;
            int x = i % nx, y = i / nx;
            Vec2 p = v2(cell_center(x), cell_center(y));
            double q = -(0.26 + 0.66 * late) * coreMult * double(z.core[i]) / 1000.0 +
                       0.54 * std::min(2.0, double(z.room[i]) / 1000.0);
            i64 fall = cell_fall_step(*gi, x, y);
            if (fall >= 0) {
                double eta = std::min(22.0, (p - here).len() / double(cf->run_v));
                q -= 12.5 * clamp01((now + 48.0 + eta - double(fall)) / 42.0);
            }
            // Escape deadline urgency (prevents island collapse traps!)
            int esc = escapeDash[i];
            if (esc >= 0 && esc < 50000) {
                double margin = double(esc - now);
                if (margin < 55.0) q -= 16.0 * clamp01((55.0 - margin) / 40.0);
            }
            double closest = 100.0, second = 100.0;
            for (int k = 0; k < n; ++k) {
                if (!agents[k].active || !agents[k].enemy) continue;
                double d = (p - predOf(k, 2).pos()).len() / 1000.0;
                if (d < closest) {
                    second = closest;
                    closest = d;
                } else {
                    second = std::min(second, d);
                }
                if (agents[k].ready < 7) q -= (hand ? 0.78 : 1.38) * std::max(0.0, 3.9 - d);
            }
            if (closest < 90.0) {
                q -= (hand ? 0.46 : 0.17) * std::max(0.0, closest - 5.1);
                if (closest > cf->see_r / 1000.0 + 0.15) q += double(z.brush[i]) * (hand ? 5.2 : 2.4);
            }
            if (focus >= 0 && closest < 9.1 && flank > 0.10) {
                bool blk = hasWall(p, predOf(focus, 2).pos(), now);
                if (hand && !blk) q += 5.0 * flank * clamp01((8.4 - closest) / 3.0);
                if (!hand && blk && agents[focus].ready < 6) q += 2.7 * flank * clamp01((8.6 - closest) / 3.0);
            }
            // Stronger anti-pinch in FFA!
            double pinchW = (aliveEnemies >= 2) ? 1.15 : 0.85;
            q -= pinchW * std::max(0.0, 5.6 - second);
            if (ds == D_GROUND || ds == D_RISE) {
                q -= recoveryFactor * 0.65 * std::min(6.0, (dpos(obs->my_dart()) - p).len() / 1000.0);
            }
            stratField[i] = float(q);
            pq.push({float(q), i});
        }
        while (!pq.empty()) {
            auto [val, i] = pq.top();
            pq.pop();
            if (val != stratField[i]) continue;
            for (const auto& e : z.edges[i]) {
                float cand = val - e.cost * 0.54f;
                if (cand > stratField[e.to]) {
                    stratField[e.to] = cand;
                    pq.push({cand, e.to});
                }
            }
        }
        for (int i = 0; i < N; ++i) {
            if (z.usable[i]) continue;
            float best = -99.0f;
            int x = i % nx, y = i / nx;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (z.map.inside(x + dx, y + dy) && z.usable[(y + dy) * nx + (x + dx)])
                        best = std::max(best, stratField[(y + dy) * nx + (x + dx)]);
                }
            }
            stratField[i] = best - 0.6f;
        }
    }

    // --- Aiming & Throw Quality ---
    void prepEvasions(int k) {
        TrackedAgent& ag = agents[k];
        int react = std::min(FUTURE - 1, int(cf->delay) + 1);
        for (int m = 0; m < NMODELS; ++m) {
            Vec2 side = (ag.hyp[m].b[react].pos() - here).unit().perpL();
            for (int opt = 0; opt < 4; ++opt) {
                SimBody b = ag.hyp[m].b[react];
                if (b.st == S_RECALL) {
                    b.st = S_FREE;
                    b.timer = 0;
                }
                EvasionPath& ev = ag.evade[m][opt];
                Vec2 mv = (opt & 1) ? side : (side * (-1.0));
                ev.pt[react] = b.pos();
                bool canDash = (opt >= 2 && ag.obsP.cd <= lag + react);
                for (int j = react; j < FUTURE; ++j) {
                    if (canDash && b.st == S_FREE) {
                        applyAction(b, A_DASH, mv, ag.hand);
                        canDash = false;
                    }
                    predictBodyStep(b, mv, now + j);
                    ev.pt[j + 1] = b.pos();
                }
            }
        }
    }

    double evalThrowAim(int k, Vec2 origin, Vec2 aim, double cutoff) const {
        const TrackedAgent& ag = agents[k];
        double total = 0.0;
        int startJ = int(cf->throw_pre);
        int react = int(cf->delay) + 1;
        double padR = hitRad + 175.0;
        double padR2 = padR * padR;
        auto contact = [&](Vec2 a, Vec2 b) {
            double d2 = seg_origin_sq(a, b);
            if (d2 > padR2) return 0.0;
            return clamp01((padR - std::sqrt(d2)) / 335.0);
        };
        for (int m = 0; m < NMODELS; ++m) {
            const MotionHyp& mh = ag.hyp[m];
            double natural = 0.0, early = 0.0, parry = 0.0;
            array<double, 4> ev{};
            for (int j = startJ; j < FUTURE; ++j) {
                double fa = flightDist[j], fb = std::min(cutoff, flightDist[j + 1]);
                if (fa > cutoff || fb < fa || fa >= cf->range) break;
                Vec2 pA = origin + aim * fa, pB = origin + aim * fb;
                double cov = contact(pA - mh.b[j].pos(), pB - mh.b[j + 1].pos());
                natural = std::max(natural, cov);
                if (j < react) {
                    early = std::max(early, cov);
                } else {
                    for (int u = 0; u < 4; ++u) {
                        const auto& ep = ag.evade[m][u].pt;
                        ev[u] = std::max(ev[u], contact(pA - ep[j], pB - ep[j + 1]));
                    }
                    int canStart = j + 1 - int(cf->slash_pre);
                    if (cf->block && canStart >= react && ag.ready <= canStart && mh.b[canStart].st == S_FREE) {
                        double sep = (pA - mh.b[canStart].pos()).len();
                        if (sep <= cf->slash_reach + 200.0) {
                            parry = std::max(parry, clamp01((cf->slash_reach + 200.0 - sep) / 420.0));
                        }
                    }
                }
            }
            double avgEv = 0.25 * (ev[0] + ev[1] + ev[2] + ev[3]);
            double minEv = std::min({ev[0], ev[1], ev[2], ev[3]});
            double distW = ag.occupied * 0.20;
            double parryFactor = (mem[k].parries > 0 ? 0.65 : 0.56) - 0.18 * ag.occupied;
            double late = ((0.44 + distW) * natural + (0.29 - 0.4 * distW) * avgEv + (0.27 - 0.6 * distW) * minEv) *
                          (1.0 - parryFactor * parry);
            total += mh.w * (ag.enemy ? std::max(early, late) : std::max(natural, avgEv));
        }
        return total;
    }

    BestShot findBestShot(Vec2 origin) const {
        BestShot best;
        for (int k = 0; k < n; ++k) {
            const TrackedAgent& ag = agents[k];
            if (!ag.active || !ag.enemy || ag.dist > cf->range + 3500.0 || ag.conf < 0.17) continue;
            array<Vec2, 34> dirs{};
            int cnt = 0;
            auto addDir = [&](Vec2 v) {
                v = v.unit();
                if (v.sq() < 0.5) return;
                for (int i = 0; i < cnt; ++i)
                    if (dirs[i].dot(v) > 0.99985) return;
                if (cnt < int(dirs.size())) dirs[cnt++] = v;
            };
            Vec2 wMean{};
            for (int m = 0; m < NMODELS; ++m) {
                const MotionHyp& mh = ag.hyp[m];
                double bestErr = 1e30;
                Vec2 bestD{};
                for (int j = int(cf->throw_pre) + 1; j <= FUTURE && flightDist[j - 1] < cf->range; ++j) {
                    Vec2 del = mh.b[j].pos() - origin;
                    double err = std::abs(flightDist[j] - del.len());
                    if (err < bestErr) {
                        bestErr = err;
                        bestD = del;
                    }
                }
                addDir(bestD);
                wMean = wMean + bestD.unit() * mh.w;
            }
            addDir(wMean);
            addDir(ag.hyp[0].b[0].pos() - origin);
            addDir(wMean + wMean.perpL() * 0.085);
            addDir(wMean - wMean.perpL() * 0.085);
            for (int m : {0, 1, 8, 11}) {
                for (int u = 0; u < 2; ++u) {
                    Vec2 at{};
                    double err = 1e30;
                    for (int j = int(cf->delay) + 2; j <= FUTURE && flightDist[j - 1] < cf->range; ++j) {
                        Vec2 d = ag.evade[m][u].pt[j] - origin;
                        double e = std::abs(d.len() - flightDist[j]);
                        if (e < err) {
                            err = e;
                            at = d;
                        }
                    }
                    addDir(at);
                }
            }
            for (int i = 0; i < cnt; ++i) {
                Vec2 aim = dirs[i];
                Vec2 endPt = origin + aim * double(cf->range);
                i64 hx = 0, hy = 0;
                double cutoff = double(cf->range);
                if (seg_wall(terrainAt(now).map, iround(origin.x), iround(origin.y),
                             iround(endPt.x), iround(endPt.y), hx, hy)) {
                    cutoff = std::min(cutoff, (v2(hx, hy) - origin).len());
                }
                if (cutoff < 100.0) continue;
                double qval = evalThrowAim(k, origin, aim, cutoff) * ag.conf;
                for (int q = 0; q < n; ++q) {
                    if (q == k || !agents[q].active || agents[q].dist > cf->range + 2200.0) continue;
                    Vec2 rel = predOf(q, 0).pos() - origin;
                    double along = rel.dot(aim);
                    if (along < -600.0 || along > cutoff + 2000.0 || std::abs(rel.dot(aim.perpL())) > 3400.0) continue;
                    double multiW = agents[q].enemy ? 0.36 : -2.2;
                    qval += evalThrowAim(q, origin, aim, cutoff) * multiW * agents[q].conf;
                }
                // Stranded wall-drop penalty
                if (cutoff < cf->range - 10.0 && cutoff > cf->pick_r + 200.0) qval -= 0.045;
                if (qval > best.quality) best = {aim, qval, k};
            }
            // Local angular refinement around best direction for this target
            if (best.target == k && best.quality > 0.12) {
                Vec2 baseDir = best.dir;
                Vec2 perp = baseDir.perpL();
                for (double off : {-0.075, -0.038, 0.038, 0.075}) {
                    Vec2 aim = (baseDir + perp * off).unit();
                    Vec2 endPt = origin + aim * double(cf->range);
                    i64 hx = 0, hy = 0;
                    double cutoff = double(cf->range);
                    if (seg_wall(terrainAt(now).map, iround(origin.x), iround(origin.y),
                                 iround(endPt.x), iround(endPt.y), hx, hy)) {
                        cutoff = std::min(cutoff, (v2(hx, hy) - origin).len());
                    }
                    if (cutoff < 100.0) continue;
                    double qval = evalThrowAim(k, origin, aim, cutoff) * ag.conf;
                    for (int q = 0; q < n; ++q) {
                        if (q == k || !agents[q].active || agents[q].dist > cf->range + 2200.0) continue;
                        Vec2 rel = predOf(q, 0).pos() - origin;
                        double along = rel.dot(aim);
                        if (along < -600.0 || along > cutoff + 2000.0 || std::abs(rel.dot(aim.perpL())) > 3400.0) continue;
                        double multiW = agents[q].enemy ? 0.36 : -2.2;
                        qval += evalThrowAim(q, origin, aim, cutoff) * multiW * agents[q].conf;
                    }
                    if (cutoff < cf->range - 10.0 && cutoff > cf->pick_r + 200.0) qval -= 0.045;
                    if (qval > best.quality) best = {aim, qval, k};
                }
            }
        }
        return best;
    }

    // --- Position & Route Evaluation ---
    double evalPos(Vec2 q, int dt, bool picked = false) const {
        const PhaseTerrain& z = terrainAt(now + dt);
        double room = z.sample(z.room, q) / 1000.0;
        double core = z.sample(z.core, q) / 1000.0;
        double late = clamp01((now - cf->col_start + 75.0) / 110.0);
        double coreMult = isNarrowMap ? 1.30 : 1.0;

        double v = -(0.72 + 0.94 * late) * coreMult * core + 0.90 * std::min(1.7, room);
        v += (1.0 + 2.4 * flank) * terrains[size_t(stratPhase)].sample(stratField, q);
        if (room < 0.38) v -= 1.70 * (0.38 - room);

        int cell = cell_of_point(*cf, gi->M(), iround(q.x), iround(q.y), now + dt);
        int gx = std::clamp(cell_index(iround(q.x)), 0, gi->M().nx - 1);
        int gy = std::clamp(cell_index(iround(q.y)), 0, gi->M().ny - 1);
        i64 fall = cell_fall_step(*gi, gx, gy);
        if (fall >= 0) v -= 17.5 * clamp01(1.0 - double(fall - now - dt) / 36.0);
        // Escape deadline check
        int escD = escapeDash[gy * gi->M().nx + gx];
        if (escD >= 0 && escD < 50000) {
            double rem = double(escD - (now + dt));
            if (rem < 42.0) v -= 22.0 * clamp01((42.0 - rem) / 32.0);
        }

        bool armed = (obs->my_dart().st == D_HAND) || picked;
        double nearE = 100.0, secE = 100.0, distFocus = 0.0;
        for (int k = 0; k < n; ++k) {
            if (!agents[k].active) continue;
            Vec2 ep = predOf(k, dt).pos();
            double d = (q - ep).len() / 1000.0;
            if (!agents[k].enemy) {
                v -= 1.6 * std::max(0.0, 1.9 - d);
                continue;
            }
            if (d < nearE) {
                secE = nearE;
                nearE = d;
            } else {
                secE = std::min(secE, d);
            }
            if (k == focus) distFocus = d;
            if (agents[k].ready <= dt + 1) {
                double keepDist = armed ? (aliveEnemies >= 2 ? 2.85 : 2.55) : 4.75;
                v -= (armed ? 1.60 : 2.75) * std::max(0.0, keepDist - d);
            }
            // Guard enemy's grounded dart in 1v1 (and FFA endgame when 1 enemy remains)
            if (aliveEnemies == 1 && armed && k == focus && obs->d[k].st == D_GROUND && d < 8.0) {
                Vec2 item = dpos(obs->d[k]);
                double enWalk = (ep - item).len() / 1000.0;
                double myWalk = (q - item).len() / 1000.0;
                double open = (!hasWall(q, item, now + dt) && !hasWall(q, ep, now + dt)) ? 1.0 : 0.35;
                double guard = clamp01((enWalk - 1.15) / 2.5) * clamp01((7.2 - enWalk) / 2.0);
                v += 2.5 * open * guard * clamp01((enWalk + 0.65 - myWalk) / 2.2);
            }
            // Pit-behind-me kick hazard vs pit-behind-enemy opportunity (active from tick 0!)
            if (d < 5.35) {
                bool enemyUnarmed = (agents[k].ready > dt - 1);
                bool dashReady = (agents[k].obsP.cd <= lag + dt + 4);
                if (enemyUnarmed || (dashReady && d < 3.4)) {
                    Vec2 dir = q - ep;
                    bool pitMe = kickLandsInPit(q, dir, now + dt);
                    if (pitMe) {
                        double maxRange = dashReady ? 5.35 : 3.20;
                        double nearK = clamp01((maxRange - d) / (maxRange - 1.2));
                        double baseCost = enemyUnarmed ? (aliveEnemies == 1 ? 8.8 : 7.4) : 3.0;
                        double cost = baseCost + (aliveEnemies == 1 ? 7.8 : 6.2) * late;
                        if (dashReady && enemyUnarmed) cost *= 1.28;
                        v -= cost * nearK;
                    }
                    if (!armed && enemyUnarmed && d < 4.6) {
                        double nearK = clamp01((5.15 - d) / 2.9);
                        v += (1.75 + 2.35 * late) * (kickLandsInPit(ep, dir * (-1.0), now + dt) ? 1.0 : 0.0) * nearK;
                    }
                }
            }
            // Extra cover bonus behind walls when unarmed and dart is guarded
            if (!armed && recoveryFactor < 0.55 && agents[k].ready <= dt + 2 && d < 7.0 && hasWall(q, ep, now + dt)) {
                v += 1.4;
            }
        }
        if (focus >= 0) {
            // Stay outside 1.5m instant kick range (~2.15m+) even at max pressure unless slashing!
            double ideal = (agents[focus].ready < dt + 3) ? (aliveEnemies >= 2 ? 4.35 : 4.0) : (2.95 - 0.85 * pressure);
            if (armed) {
                double pull = (aliveEnemies > 1 ? 0.68 + 0.95 * pressure : 1.42 + 2.30 * pressure);
                v -= pull * std::max(0.0, distFocus - ideal);
            } else if (obs->my_dart().st != D_GROUND && obs->my_dart().st != D_RISE) {
                v -= 0.38 * std::max(0.0, distFocus - 6.0);
            }
        }
        if (aliveEnemies > 1) v -= 1.85 * std::max(0.0, 5.95 - secE);
        if (cell == C_GRASS && nearE > cf->see_r / 1000.0) {
            v += armed ? 1.75 : 0.55;
            if (obs->me().expose <= dt && armed) v += 0.85;
        }
        const Dart& md = obs->my_dart();
        if (!picked && (md.st == D_GROUND || md.st == D_RISE)) {
            double d = (dpos(md) - q).len() / 1000.0;
            v -= recoveryFactor * 1.45 * std::min(6.0, std::max(0.0, d - cf->pick_r / 1000.0));
        }
        return v;
    }

    SimPath simRoute(const CandRoute& r) const {
        SimPath path;
        SimBody b(obs->me());
        bool hand = (obs->my_dart().st == D_HAND);
        if (b.st == S_RECALL && r.action != A_RECALL && (r.move.sq() > 0.0 || r.action != A_NONE)) {
            b.st = S_FREE;
            b.timer = 0;
        }
        applyAction(b, r.action, r.aim, hand);
        Vec2 mv = r.move;
        path.p[0] = here;
        path.st[0] = b.st;
        for (int j = 0; j < HORIZON; ++j) {
            if (r.turnAt == j) mv = r.turnMove;
            if (r.follow == j) applyAction(b, A_MELEE, {1.0, 0.0}, hand);
            SimBody old = b;
            if (!stepBody(b, mv, now + j)) {
                bool locked = (old.st != S_FREE && old.st != S_THROW && old.st != S_THROWN);
                if (j == 0 || locked) path.terrainPenalty = std::max(path.terrainPenalty, 300.0 - 4.0 * j);
                else path.terrainPenalty = std::max(path.terrainPenalty, std::max(0.0, (6.0 - j) * 0.78));
                b = old;
                mv = {};
                if (!stepBody(b, mv, now + j)) {
                    b.x = old.x;
                    b.y = old.y;
                    b.vx = b.vy = 0;
                }
            }
            path.p[j + 1] = b.pos();
            path.st[j + 1] = b.st;
            if (obs->my_dart().st == D_GROUND && path.pickupTick > j &&
                (b.pos() - dpos(obs->my_dart())).sq() <= double(cf->pick_r * cf->pick_r)) {
                path.pickupTick = j;
            }
        }
        return path;
    }

    Vec2 bestMeleeAim(const SimPath& path, int hitTick) const {
        if (focus < 0) return {1.0, 0.0};
        Vec2 bestDir{};
        double bestW = -1.0;
        for (int k = 0; k < n; ++k) {
            if (!agents[k].active || !agents[k].enemy) continue;
            Vec2 v{};
            double w = 0.0;
            for (const MotionHyp& mh : agents[k].hyp) {
                Vec2 d = mh.b[hitTick].pos() - path.p[hitTick];
                double f = mh.w * clamp01((cf->slash_reach + 750.0 - d.len()) / 800.0);
                v = v + d.unit() * f;
                w += f;
            }
            w *= agents[k].conf;
            if (w > bestW) {
                bestW = w;
                bestDir = v;
            }
        }
        Vec2 u = bestDir.unit();
        return u.sq() > 0.5 ? u : (predOf(focus, 0).pos() - here).unit();
    }

    double evalMelee(const SimPath& path, Vec2 aim, int hitTick, bool armed, double* exactProbOut = nullptr) const {
        if (exactProbOut) *exactProbOut = 0.0;
        if (hitTick < 1 || hitTick > HORIZON) return 0.0;
        Vec2 self = path.p[hitTick];
        double res = 0.0;
        double maxExact = 0.0;
        double late = clamp01((now - cf->col_start + 10.0) / 90.0);
        for (int k = 0; k < n; ++k) {
            const TrackedAgent& ag = agents[k];
            if (!ag.active || ag.dist > 7500.0) continue;
            double sc = 0.0;
            double exProb = 0.0;
            for (int m = 0; m < NMODELS; ++m) {
                const SimBody& b = ag.hyp[m].b[hitTick];
                Vec2 del = b.pos() - self;
                double d = del.len();
                double reach = double(armed ? cf->slash_reach : cf->kick_reach);
                if (d > reach + 250.0 || (!armed && kickProtected(ag.hyp[m].b[hitTick - 1]))) continue;
                if (d > cf->body_r && del.dot(aim) < d * double(armed ? cf->slash_cos : cf->kick_cos) / 1000.0)
                    continue;
                if (hasWall(self, b.pos(), now + hitTick - 1)) continue;
                exProb += clamp01((reach + 70.0 - d) / 240.0) * ag.hyp[m].w;
                double strength = armed ? (33.0 + 13.0 * pressure) : (12.0 + 5.0 * late);
                if (!armed) {
                    bool pitKill = kickLandsInPit(b.pos(), del, now + hitTick);
                    if (pitKill) strength += 16.0 + 6.5 * late;
                    if (b.st == S_DASH || b.st == S_RECALL || b.st == S_SLASHED || b.st == S_KICKED) strength += 2.4;
                    if (aliveEnemies >= 2 && ag.ready <= hitTick && !pitKill) strength *= 0.65;
                }
                sc += strength * clamp01((reach + 205.0 - d) / 425.0) * ag.hyp[m].w;
            }
            if (ag.enemy) maxExact = std::max(maxExact, exProb * ag.conf);
            res += sc * (ag.enemy ? ag.conf : -2.2);
        }
        if (exactProbOut) *exactProbOut = maxExact;
        return res;
    }

    double evaluateRoute(CandRoute r, const BestShot& shot) const {
        SimPath path = simRoute(r);
        double val = -path.terrainPenalty;
        val += 0.20 * evalPos(path.p[3], 3, path.pickupTick < 3) +
               0.40 * evalPos(path.p[7], 7, path.pickupTick < 7) +
               0.40 * evalPos(path.p[HORIZON], HORIZON, path.pickupTick < HORIZON);

        bool armed = (obs->my_dart().st == D_HAND);
        if (path.pickupTick < 99 && r.action != A_RECALL) val += 4.5 - 0.19 * path.pickupTick;

        bool strike = (r.action == A_MELEE || r.follow >= 0);
        bool isSlash = strike && armed;
        int hitTick = int(armed ? cf->slash_pre : cf->kick_pre) + std::max(0, r.follow);
        Vec2 strikeAim = (r.follow >= 0) ? bestMeleeAim(path, hitTick) : r.aim;
        if (r.parryIdx >= 0 && hitTick >= 1 && hitTick <= HORIZON)
            strikeAim = (threats[r.parryIdx].seg[hitTick - 1].a - path.p[hitTick]).unit();

        double meleeExactProb = 0.0;
        if (strike) {
            double mv = evalMelee(path, strikeAim, hitTick, armed, &meleeExactProb);
            double disc = 1.0 / (1.0 + 0.085 * std::max(0, r.follow));
            val += disc * mv - (armed ? 4.1 : 3.8);
        }

        if (r.action == A_THROW) {
            double need = (n == 2) ? 0.296 : (aliveEnemies > 1 ? 0.232 : 0.280);
            double ffaKillBoost = 1.0;
            if (shot.target >= 0) {
                const TrackedAgent& tgt = agents[shot.target];
                if (tgt.ready > 4) need -= (n == 2 ? 0.095 : 0.075);
                else need += 0.22 * clamp01((tgt.dist - 3500.0) / 2150.0);
                if (tgt.hand && mem[shot.target].parries > 0)
                    need += 0.155 * clamp01((tgt.dist - 3200.0) / 1700.0);
                need -= 0.085 * tgt.occupied;
                if (tgt.obsP.st != S_STUN && parryStunUntil[shot.target] <= now)
                    need += 0.12 * clamp01((now - cf->col_start) / 90.0);
                if (shot.target == focus && tgt.obsP.st != S_STUN && parryStunUntil[shot.target] <= now)
                    need += 0.15 * pressure * clamp01((tgt.dist - 2100.0) / 1900.0);
                if (parryStunUntil[shot.target] > now + 2) need -= 0.13;
                if (n == 4 && aliveEnemies >= 2 && (tgt.occupied > 0.25 || tgt.ready > 5 || tgt.obsP.st == S_STUN))
                    ffaKillBoost = 1.13;
            }
            val += 25.0 * ffaKillBoost * (shot.quality - (n == 2 ? 1.325 : 1.27) * need);
            for (int k = 0; k < n; ++k) {
                if (!agents[k].active || !agents[k].enemy) continue;
                if (agents[k].ready <= 2 && agents[k].obsP.st == S_FREE && parryStunUntil[k] <= now &&
                    agents[k].dist < 5400.0 && agents[k].occupied < 0.25 &&
                    !hasWall(here, predOf(k, 0).pos(), now)) {
                    double missRisk = clamp01(0.65 - shot.quality);
                    val -= (k == shot.target ? 2.8 : 4.0) * missRisk * clamp01((5400.0 - agents[k].dist) / 2300.0);
                }
            }
        }

        if (r.action == A_DASH) {
            val -= 1.85 - 1.1 * pressure;
            if (focus >= 0 && agents[focus].ready < 7 && nearestDist < 7900.0 && !hiddenFrom(focus, now))
                val -= (aliveEnemies >= 2 ? 5.2 : 4.8);
            if (obs->my_dart().st == D_GROUND && path.pickupTick <= 6) val += 2.6;
        }

        if (r.action == A_RECALL) {
            double d = (dpos(obs->my_dart()) - here).len() / 1000.0;
            val += std::min(6.4, 1.2 + 0.85 * d) + 1.6 * (1.0 - recoveryFactor);
            if (obs->me().st == S_RECALL) val += double(cf->recall_pre - obs->me().timer) * 0.58;
            bool exposedNear = false, allSafe = true;
            for (int k = 0; k < n; ++k) {
                if (!agents[k].active || !agents[k].enemy) continue;
                if (agents[k].ready <= 6 && agents[k].dist < 6200.0) {
                    if (!hasWall(here, predOf(k, 0).pos(), now)) {
                        exposedNear = true;
                        allSafe = false;
                    } else if (agents[k].dist < 3100.0) {
                        allSafe = false;
                    }
                }
            }
            if (exposedNear) val -= 3.0;
            else if (allSafe) val += 1.8;
        }

        // Simulate our own dart trajectory along this route (for boomerang-yank kills & clash!)
        array<Seg, HORIZON> ownSeg{};
        {
            Dart d = obs->my_dart();
            int start = 0;
            if (r.action == A_THROW || obs->me().st == S_THROW) {
                start = int(r.action == A_THROW ? cf->throw_pre : obs->me().timer);
                d.x = iround(path.p[start].x);
                d.y = iround(path.p[start].y);
                d.st = D_OUT;
                d.left = cf->range;
                d.age = 0;
                Vec2 aim = (r.action == A_THROW) ? r.aim : (v2(obs->me().ax, obs->me().ay) * 0.001);
                d.vx = iround(aim.x * 1000.0);
                d.vy = iround(aim.y * 1000.0);
            } else if (r.action == A_RECALL) {
                start = int((obs->me().st == S_RECALL ? obs->me().timer : cf->recall_pre) - 1);
                d.st = D_CALL;
                d.age = 0;
            }
            array<double, MAXP> retHit{};
            for (int j = start; j < HORIZON && dart_flying(d.st); ++j) {
                bool isRet = (d.st == D_BACK || d.st == D_CALL);
                ownSeg[j] = stepDart(d, path.p[j + 1], path.p[j], now + j);
                if (isRet) {
                    for (int k = 0; k < n; ++k) {
                        if (!agents[k].active) continue;
                        double hp = 0.0;
                        for (int m : {0, 1, 2, 3, 4, 8}) {
                            const MotionHyp& mh = agents[k].hyp[m];
                            double d2 = seg_origin_sq(ownSeg[j].a - mh.b[j].pos(), ownSeg[j].b - mh.b[j + 1].pos());
                            if (d2 < (hitRad + 310.0) * (hitRad + 310.0))
                                hp += mh.w * clamp01((hitRad + 310.0 - std::sqrt(d2)) / 450.0);
                        }
                        retHit[k] = std::max(retHit[k], hp / (1.0 + 0.04 * j));
                    }
                    if (d.st == D_HAND) val += 1.45 * (1.0 - double(j) / double(HORIZON));
                }
            }
            for (int k = 0; k < n; ++k) val += retHit[k] * (agents[k].enemy ? 21.5 : -28.0);
        }

        // Defeated / interrupted probability for enemies
        array<array<double, HORIZON + 1>, MAXP> defeated{};
        array<double, MAXP> interrupted{};
        if (strike || dart_flying(obs->my_dart().st) || r.action == A_THROW || r.action == A_RECALL) {
            for (int k = 0; k < n; ++k) {
                const TrackedAgent& ag = agents[k];
                if (!ag.active || !ag.enemy || ag.dist > cf->range + 2100.0) continue;
                for (const MotionHyp& mh : ag.hyp) {
                    if (mh.w < 0.012) continue;
                    double prev = 0.0;
                    for (int j = 0; j < HORIZON; ++j) {
                        double ch = 0.0;
                        if (ownSeg[j].on) {
                            double d2 = seg_origin_sq(ownSeg[j].a - mh.b[j].pos(), ownSeg[j].b - mh.b[j + 1].pos());
                            if (d2 < (hitRad + 110.0) * (hitRad + 110.0)) {
                                double reactM = (j <= cf->delay || mh.b[j].st == S_STUN || mh.b[j].st == S_SLASHED) ? 0.92 : 0.55;
                                ch = reactM * clamp01((hitRad + 110.0 - std::sqrt(d2)) / 270.0);
                            }
                        }
                        if (isSlash && j + 1 == hitTick) {
                            Vec2 del = mh.b[hitTick].pos() - path.p[hitTick];
                            double dl = del.len();
                            if (dl < cf->slash_reach + 165.0 &&
                                (dl < cf->body_r || del.dot(strikeAim) >= dl * cf->slash_cos / 1000.0) &&
                                !hasWall(path.p[hitTick], mh.b[hitTick].pos(), now + j)) {
                                ch = std::max(ch, 0.98 * clamp01((cf->slash_reach + 165.0 - dl) / 315.0));
                            }
                        }
                        if (strike && !armed && j + 1 == hitTick && !kickProtected(mh.b[j])) {
                            Vec2 del = mh.b[hitTick].pos() - path.p[hitTick];
                            double dl = del.len();
                            if (dl < cf->kick_reach + 165.0 &&
                                (dl < cf->body_r || del.dot(strikeAim) >= dl * cf->kick_cos / 1000.0) &&
                                !hasWall(path.p[hitTick], mh.b[hitTick].pos(), now + j)) {
                                interrupted[k] += mh.w * clamp01((cf->kick_reach + 165.0 - dl) / 315.0);
                            }
                        }
                        prev = std::max(prev, ch);
                        defeated[k][j + 1] += mh.w * prev;
                    }
                }
            }
        }

        // Survival multiplier: in FFA with 3+ players alive, dying is much worse than a 1v1 draw!
        double ffaSurvive = (aliveEnemies >= 2) ? 1.18 : 1.0;

        // Evaluate all dart threats (known + phantom + crossfire) with fast AABB reject
        double specRisk = 0.0;
        array<double, MAXP> maxKnown{}, meanKnown{}, blockGain{};
        for (const ThreatArc& th : threats) {
            double worst = 0.0;
            double pad = th.known ? (th.returning ? 640.0 : 310.0) : 430.0;
            double checkR = hitRad + pad;
            double checkR2 = checkR * checkR;
            for (int j = 0; j < HORIZON; ++j) {
                const Seg& s = th.seg[j];
                if (!s.on) continue;
                // Parry check (before dart moves on step j!) with safety margin against prediction jitter
                if (isSlash && j + 1 == hitTick && cf->block) {
                    Vec2 del = s.a - path.p[j + 1];
                    double dl = del.len();
                    double safeReach = th.returning ? (cf->slash_reach - 110.0) : (cf->slash_reach - 35.0);
                    double safeCos = th.returning ? (cf->block_cos + 12.0) : (cf->block_cos + 4.0);
                    if (dl <= safeReach &&
                        (dl < 1.0 || del.dot(strikeAim) >= dl * safeCos / 1000.0) &&
                        !hasWall(s.a, path.p[j + 1], now + j)) {
                        if (th.known) {
                            double retDist = agents[th.owner].active ? (predOf(th.owner, j).pos() - s.a).len() : 0.0;
                            double reward = (10.5 + 10.2 * clamp01((retDist - 900.0) / 3400.0)) /
                                            (1.0 + 0.090 * std::max(0, r.follow));
                            blockGain[th.owner] += reward * th.weight;
                        }
                        break;
                    }
                }
                // Dart-vs-dart clash check
                bool clashed = cf->clash && ownSeg[j].on &&
                               (ownSeg[j].a - s.a).sq() > double(4 * cf->dart_r * cf->dart_r) &&
                               seg_origin_sq(ownSeg[j].a - s.a, ownSeg[j].b - s.b) <= double(4 * cf->dart_r * cf->dart_r);
                if (clashed && (s.a - path.p[j]).len() > hitRad + cf->dart_v * 0.72) break;

                // Fast AABB reject before swept segment distance
                const Vec2& p0 = path.p[j];
                const Vec2& p1 = path.p[j + 1];
                if (std::max(s.a.x, s.b.x) + checkR < std::min(p0.x, p1.x) ||
                    std::min(s.a.x, s.b.x) - checkR > std::max(p0.x, p1.x) ||
                    std::max(s.a.y, s.b.y) + checkR < std::min(p0.y, p1.y) ||
                    std::min(s.a.y, s.b.y) - checkR > std::max(p0.y, p1.y)) {
                    if (clashed) break;
                    continue;
                }
                double d2 = seg_origin_sq(s.a - p0, s.b - p1);
                if (d2 < checkR2) {
                    double d = std::sqrt(d2);
                    double risk = 0.0;
                    if (th.known) {
                        risk = (d <= hitRad) ? (1.0 + 0.30 * clamp01((hitRad - d) / 350.0))
                                             : (0.65 * clamp01((hitRad + pad - d) / pad));
                        risk *= (122.0 * ffaSurvive) / (1.0 + 0.145 * j);
                    } else {
                        int freeT = 0;
                        for (int u = std::max(0, th.signal); u <= j; ++u)
                            if (path.st[u] == S_FREE || path.st[u] == S_RECALL) ++freeT;
                        double reactM = (freeT <= 1) ? 1.0 : (freeT == 2) ? 0.85 : (freeT == 3) ? 0.54 : 0.31;
                        risk = (aliveEnemies > 1 ? 52.0 : 46.0) * reactM *
                               clamp01((hitRad + pad - d) / (pad + 250.0)) / (1.0 + 0.055 * j);
                    }
                    if (!th.known) {
                        int fireRel = std::clamp(th.signal - int(cf->delay) - 1, 0, HORIZON);
                        risk *= 1.0 - 0.85 * defeated[th.owner][fireRel];
                        if (fireRel >= hitTick) risk *= 1.0 - 0.95 * interrupted[th.owner];
                    } else if (aliveEnemies == 1 && j > 0) {
                        double sureKill = (isSlash && hitTick <= j) ? 0.72 : 0.35;
                        risk *= 1.0 - sureKill * defeated[th.owner][j];
                    }
                    worst = std::max(worst, risk);
                }
                if (clashed) break;
            }
            if (th.known) {
                maxKnown[th.owner] = std::max(maxKnown[th.owner], worst);
                meanKnown[th.owner] += th.weight * worst;
            } else {
                specRisk += th.weight * worst;
            }
        }
        double totalBlockGain = 0.0;
        for (int k = 0; k < n; ++k) {
            totalBlockGain += blockGain[k];
            val += blockGain[k] - 0.48 * maxKnown[k] - 0.52 * meanKnown[k];
        }
        val -= specRisk;
        // Surgical guard: prevent suicide mid-dash-cancel whiff-slashes when out of reach and not parrying
        if (obs->me().st == S_DASH && r.action == A_MELEE && totalBlockGain < 0.5 && meleeExactProb < 0.35) {
            val -= 10.0 * clamp01((0.35 - meleeExactProb) / 0.35);
        }

        // Evaluate dash-slash / dash-kick rushes
        array<double, MAXP> rushRisk{};
        for (const RushThreat& x : rushes) {
            Vec2 d = path.p[x.hitTick + 1] - x.center;
            if (d.sq() > (cf->slash_reach + 450.0) * (cf->slash_reach + 450.0)) continue;
            double dl = d.len();
            double cone = x.aim.dot(d) / std::max(1.0, dl);
            double aimF = 0.35 + 0.65 * clamp01((cone + 0.15) / 0.65);
            double risk = clamp01((cf->slash_reach + 420.0 - dl) / 830.0) * aimF / (1.0 + 0.09 * x.hitTick);
            bool blade = (agents[x.owner].ready <= x.hitTick);
            if (!blade) {
                bool lethal = kickLandsInPit(path.p[x.hitTick + 1], d, now + x.hitTick + 1);
                risk *= lethal ? 2.45 : (agents[x.owner].ready < x.hitTick + cf->kick_stun ? 1.65 : 0.65);
            }
            risk *= 1.0 - 0.88 * defeated[x.owner][x.hitTick];
            if (x.hitTick >= hitTick) risk *= 1.0 - 0.94 * interrupted[x.owner];
            if (!blade && (r.action == A_RECALL || path.st[x.hitTick] == S_RECALL)) risk *= 1.65;
            if (isSlash && hitTick <= x.hitTick + 1 && hitTick >= x.hitTick - 2) {
                int ahead = x.hitTick + 1 - hitTick;
                double slide = (ahead == 0) ? 0.0
                             : (ahead == 1) ? double(cf->dash_v - 2 * cf->acc)
                             : (ahead == 2) ? double(2 * cf->dash_v - 3 * cf->acc)
                                            : double(3 * cf->dash_v - 3 * cf->acc);
                Vec2 ctr = x.center - x.heading * std::max(0.0, slide) - path.p[hitTick];
                double cl = ctr.len();
                if (ctr.dot(strikeAim) >= cl * cf->slash_cos / 1000.0 && cl < cf->slash_reach)
                    risk *= (blade && ahead == 0) ? 0.58 : 0.13;
            }
            rushRisk[x.owner] = std::max(rushRisk[x.owner], risk * x.weight);
        }
        for (int k = 0; k < n; ++k) val -= rushRisk[k] * (26.5 * ffaSurvive);

        // Close-range melee proximity threats
        for (int k = 0; k < n; ++k) {
            const TrackedAgent& ag = agents[k];
            if (!ag.active || !ag.enemy || ag.dist > 8000.0) continue;
            double mRisk = 0.0;
            for (int m : {0, 1, 2}) {
                const MotionHyp& mh = ag.hyp[m];
                double worst = 0.0;
                for (int j = 1; j <= HORIZON; ++j) {
                    const SimBody& opp = mh.b[j];
                    if (opp.st == S_STUN || opp.st == S_SLASHED || opp.st == S_KICKED) continue;
                    bool blade = (ag.ready <= j - int(cf->slash_pre));
                    Vec2 d = path.p[j] - opp.pos();
                    double d2 = d.sq();
                    double reach = double(cf->slash_reach);
                    if (d2 > (reach + 580.0) * (reach + 580.0)) continue;
                    if (hasWall(path.p[j], opp.pos(), now + j - 1)) continue;
                    double str = blade ? 30.0 : 12.0;
                    if (!blade) {
                        if (kickLandsInPit(path.p[j], d, now + j)) str = 44.0;
                        else if (ag.ready < j + cf->kick_stun) str = 29.0;
                    }
                    double dang = clamp01((reach + 550.0 - std::sqrt(d2)) / 720.0) * str / (1.0 + 0.09 * j);
                    if (strike && j >= hitTick) {
                        Vec2 tdel = mh.b[hitTick].pos() - path.p[hitTick];
                        double tl = tdel.len();
                        if (tl < reach + 150.0 && strikeAim.dot(tdel) >= 0.48 * tl)
                            dang *= 1.0 - 0.86 * clamp01((reach + 150.0 - tl) / 340.0);
                    }
                    if (r.action == A_THROW && j >= cf->throw_pre + 1) {
                        bool conn = false;
                        for (int i = int(cf->throw_pre); i < j; ++i) {
                            if (ownSeg[i].on &&
                                seg_origin_sq(ownSeg[i].a - mh.b[i].pos(), ownSeg[i].b - mh.b[i + 1].pos()) < hitRad * hitRad) {
                                conn = true;
                                break;
                            }
                        }
                        if (conn) dang *= 0.22;
                    }
                    dang *= 1.0 - 0.88 * defeated[k][j - 1];
                    if (j > hitTick) dang *= 1.0 - 0.95 * interrupted[k];
                    worst = std::max(worst, dang);
                }
                mRisk += (m == 0 ? 0.46 : m == 1 ? 0.25 : 0.29) * worst;
            }
            val -= mRisk * ag.conf * ffaSurvive;
        }

        // Anti-linear-prediction strafe bonus when armed enemy has LOS
        if (focus >= 0 && agents[focus].ready < 4 && nearestDist < 7300.0 && !hiddenFrom(focus, now)) {
            Vec2 rad = (predOf(focus, 0).pos() - here).unit();
            val += 2.25 * std::abs((path.p[4] - here).dot(rad.perpL())) / 1000.0;
        }
        // Small movement continuity & turn penalty
        if (r.move.sq() > 0.0) val += 0.08 * r.move.dot(prevMove);
        if (r.turnAt >= 0) val -= 0.14;
        return val;
    }

    // --- 4v4 Team Message Encoding ---
    i64 encodeTeamMsg(const Obs& o) const {
        if (cf->mode != M_TEAM) return 0;
        const Map& m = gi->M();
        i64 gx = iclamp(rdiv(o.me().x * 127, imax(1, m.width())), 0, 127);
        i64 gy = iclamp(rdiv(o.me().y * 127, imax(1, m.height())), 0, 127);
        i64 ds = (o.my_dart().st == D_HAND) ? 0 : (dart_flying(o.my_dart().st) ? 1 : 2);
        return (ds << 14) | (gy << 7) | gx;
    }

    // --- Main Decision ---
    Action decide(const Obs& o) {
        wallSlideCalls = 0;
        obs = &o;
        now = int(o.t);
        lag = std::min(now, int(cf->delay));
        seat = o.seat;
        here = ppos(o.me());
        myHist[now % HIST].me = o.me();
        myHist[now % HIST].dart = o.my_dart();

        Action out;
        out.msg = encodeTeamMsg(o);
        if (!o.me().alive) {
            myHist[now % HIST].act = out;
            return out;
        }

        const auto wallStart = std::chrono::steady_clock::now();
        const i64 cpuStart = thread_cpu_100ns();

        trackAgents();
        zeroDelayInference();

        threats.clear();
        rushes.clear();
        for (int k = 0; k < n; ++k) {
            if (k == seat) continue;
            bool multi = agents[k].active &&
                         (obs->d[k].st == D_BACK || obs->d[k].st == D_CALL || obs->d[k].st == D_RISE ||
                          (obs->d[k].st == D_OUT && obs->d[k].left < 4000));
            if (multi) {
                addKnownDart(k, 0, 0.35);
                addKnownDart(k, 1, 0.18);
                addKnownDart(k, 2, 0.15);
                addKnownDart(k, 3, 0.09);
                addKnownDart(k, 4, 0.09);
                addKnownDart(k, 8, 0.08);
                addKnownDart(k, 11, 0.06);
            } else {
                addKnownDart(k, 0, 1.0);
            }
            if (agents[k].active) {
                addPhantomDarts(k);
                addRushThreats(k);
                addCrossfire(k);
            }
        }

        recoveryFactor = 1.0;
        if (o.my_dart().st == D_GROUND || o.my_dart().st == D_RISE) {
            Vec2 item = dpos(o.my_dart());
            double myD = (item - here).len();
            recoveryFactor = 1.0 - 0.64 * clamp01((myD - 1900.0) / 3200.0);
            for (int k = 0; k < n; ++k) {
                if (agents[k].active && agents[k].enemy && agents[k].ready < 7) {
                    double enD = (item - predOf(k, 1).pos()).len();
                    if (enD < myD + 600.0 && enD < 3600.0) recoveryFactor *= 0.28;
                }
            }
            if (isPit(item, now + 3)) recoveryFactor *= 0.58;
        }

        updateStratField();

        pressure = 0.0;
        if (focus >= 0 && o.my_dart().st == D_HAND) {
            const TrackedAgent& tgt = agents[focus];
            pressure = clamp01(double(tgt.ready - 3) / 9.0) * tgt.conf;
            if (parryStunUntil[focus] > now + 1) pressure = std::max(pressure, 0.85);
            for (int k = 0; k < n; ++k) {
                if (k != focus && agents[k].active && agents[k].enemy && agents[k].ready < 7 && agents[k].dist < 6000.0)
                    pressure *= 0.36;
            }
        }

        bool armed = (o.my_dart().st == D_HAND);
        bool isFree = (o.me().st == S_FREE || o.me().st == S_RECALL);
        bool canCancel = (cf->dash_slash && o.me().st == S_DASH && o.me().timer > cf->dash_post &&
                          o.me().timer <= cf->dash_t + cf->dash_post);
        bool canMove = isFree || o.me().st == S_THROW || o.me().st == S_THROWN;
        if (!canMove && !canCancel) {
            myHist[now % HIST].act = out;
            return out;
        }

        BestShot shot;
        if (armed && isFree && focus >= 0 && nearestDist < cf->range + 3500.0) {
            flightDist[0] = 0.0;
            for (int j = 0; j < FUTURE; ++j) {
                i64 spd = (j < cf->throw_pre) ? 0 : imax(cf->dart_vmin, cf->dart_v - (j - cf->throw_pre) * cf->dart_dec);
                flightDist[j + 1] = std::min(double(cf->range), flightDist[j] + double(spd));
            }
            for (int k = 0; k < n; ++k)
                if (agents[k].active && agents[k].dist < cf->range + 3500.0) prepEvasions(k);
            shot = findBestShot(here + pvel(o.me()) * (cf->throw_move * 0.01 * cf->throw_pre));
        }

        CandRoute best;
        array<CandRoute, 6> beam{};
        int evalCnt = 0;
        bool timeUp = false;
        auto consider = [&](Vec2 mv, int act = A_NONE, Vec2 aim = {}, int follow = -1, int parryIdx = -1,
                            int turnAt = -1, Vec2 turnMv = {}) {
            if (timeUp) return;
            if (++evalCnt % 12 == 0 && cpuStart >= 0) {
                i64 used = thread_cpu_100ns() - cpuStart;
                if (used >= 60000 && std::chrono::steady_clock::now() - wallStart >= std::chrono::milliseconds(5)) {
                    timeUp = true;
                    return;
                }
            }
            CandRoute r{mv, aim, act, -1e20, follow, parryIdx, turnAt, turnMv};
            r.score = evaluateRoute(r, shot);
            if (r.score > best.score) best = r;
            if (turnAt < 0 && follow < 0 && (act == A_NONE || act == A_THROW)) {
                for (int j = 0; j < int(beam.size()); ++j) {
                    if (beam[j].score >= r.score) continue;
                    for (int u = int(beam.size()) - 1; u > j; --u) beam[u] = beam[u - 1];
                    beam[j] = r;
                    break;
                }
            }
        };

        // Build candidate movement directions
        vector<Vec2> dirs;
        dirs.reserve(44);
        dirs.push_back({});  // standstill
        int stride = (n > 4) ? 4 : 2;
        for (int i = 0; i < 32; i += stride) dirs.push_back(compass[i]);
        if (focus >= 0) {
            Vec2 tw = (predOf(focus, 2).pos() - here).unit();
            dirs.push_back(tw);
            dirs.push_back(tw.perpL());
            dirs.push_back(tw.perpL() * (-1.0));
            if (pressure > 0.2) {
                dirs.push_back((predOf(focus, 6, 8).pos() - here).unit());
                dirs.push_back((predOf(focus, 7, 2).pos() - here).unit());
            }
            // Boomerang-yank steering directions when our dart is returning!
            if (o.my_dart().st == D_BACK || o.my_dart().st == D_CALL) {
                Vec2 dp = dpos(o.my_dart());
                for (int dt : {3, 5, 7}) {
                    Vec2 ep = predOf(focus, dt).pos();
                    Vec2 yankPt = ep + (ep - dp).unit(1100.0);
                    Vec2 yDir = (yankPt - here).unit();
                    if (yDir.sq() > 0.5) dirs.push_back(yDir);
                }
            }
        }
        dirs.push_back((home - here).unit());
        if (o.my_dart().st == D_GROUND) dirs.push_back((dpos(o.my_dart()) - here).unit());

        // Half-speed precision movement near tight walls / collapse
        if (canMove && n <= 4 &&
            (flank > 0.18 || (now >= cf->col_start && terrainAt(now).wallNear[terrainAt(now).idx(here)] &&
                              terrainAt(now).room[terrainAt(now).idx(here)] < 600.0f))) {
            for (int j = 0; j < 32; j += 4) {
                Vec2 d = compass[j] * 0.52;
                consider(d);
                if (shot.target >= 0) consider(d, A_THROW, shot.dir);
            }
        }

        for (size_t i = 0; i < dirs.size(); ++i) {
            Vec2 d = dirs[i];
            if (canMove || i == 0 || (canCancel && i % 2 == 0)) consider(d);
            // Delayed walk-then-melee
            if (isFree && focus >= 0 && nearestDist < (armed ? 4700.0 : 3200.0) && n <= 4 && i > 0) {
                for (int del : {2, 4, 6}) {
                    Vec2 at = here + d * double(cf->run_v * del);
                    int imp = del + int(armed ? cf->slash_pre : cf->kick_pre);
                    if ((at - predOf(focus, imp).pos()).sq() < 2200.0 * 2200.0) consider(d, A_NONE, {}, del);
                }
            }
            // Active walk-in parry!
            if (armed && isFree && cf->block) {
                int bestSlot = -1, bestWait = -1;
                double bestPrio = -1.0;
                for (int u = 0; u < int(threats.size()); ++u) {
                    const ThreatArc& th = threats[u];
                    if (!th.known || th.weight < 0.30) continue;
                    for (int wait = 1; wait <= 6; ++wait) {
                        int j = wait + int(cf->slash_pre) - 1;
                        if (j >= HORIZON || !th.seg[j].on) continue;
                        Vec2 ic = here + d * double(wait * cf->run_v);
                        double dist = (th.seg[j].a - ic).len();
                        if (dist > cf->slash_reach + 120.0 || dist < hitRad - 260.0) continue;
                        double sc = 1.0 - std::abs(dist - 0.78 * cf->slash_reach) / double(cf->slash_reach) - 0.06 * wait;
                        if (sc > bestPrio) {
                            bestPrio = sc;
                            bestSlot = u;
                            bestWait = wait;
                        }
                    }
                }
                if (bestSlot >= 0) consider(d, A_NONE, {}, bestWait, bestSlot);
            }
            // Throw paired with movement
            if (shot.target >= 0 && (i <= 1 || n <= 4 || i % 2 == 0)) consider(d, A_THROW, shot.dir);
            // Dash & dash-cancel melee
            if (isFree && o.me().cd == 0 && i > 0) {
                consider(d, A_DASH, d);
                if (cf->dash_slash && focus >= 0 && nearestDist < 6600.0 &&
                    (armed || agents[focus].ready > 2 || now >= cf->col_start)) {
                    for (int mv = 1; mv < cf->dash_t; ++mv) {
                        int fol = int(cf->dash_pre) + mv;
                        Vec2 expP = here + d * double((mv + 1) * cf->dash_v);
                        if ((predOf(focus, fol).pos() - expP).sq() < 2700.0 * 2700.0)
                            consider(d, A_DASH, d, fol);
                    }
                }
            }
        }

        // Immediate melee (slash/kick enemy or immediate parry!)
        if ((isFree || canCancel) && (nearestDist < 5000.0 || !threats.empty())) {
            CandRoute r{{}, {1.0, 0.0}, A_MELEE};
            SimPath p = simRoute(r);
            int hitTick = int(armed ? cf->slash_pre : cf->kick_pre);
            if (focus >= 0) consider({}, A_MELEE, bestMeleeAim(p, hitTick));
            if (armed && cf->block && hitTick >= 1 && hitTick <= HORIZON) {
                for (const ThreatArc& th : threats) {
                    if (th.known && th.seg[hitTick - 1].on) {
                        consider({}, A_MELEE, (th.seg[hitTick - 1].a - p.p[hitTick]).unit());
                    }
                }
            }
        }

        // Dedicated analytical intercept walk-in parry candidates!
        if (armed && isFree && cf->block && !timeUp) {
            for (int u = 0; u < int(threats.size()); ++u) {
                const ThreatArc& th = threats[u];
                if (!th.known || th.weight < 0.35) continue;
                int tried = 0;
                for (int wait = 1; wait <= 6 && tried < 3; ++wait) {
                    int j = wait + int(cf->slash_pre) - 1;
                    if (j >= HORIZON || !th.seg[j].on) continue;
                    Vec2 dartPt = th.seg[j].a;
                    Vec2 dVec = th.seg[j].b - th.seg[j].a;
                    Vec2 dSide = dVec.unit().perpL();
                    // Aim for a sweet-spot ~1050mm from dartPt, offset to our side of the dart line
                    double sign = ((here - dartPt).dot(dSide) >= 0.0) ? 1.0 : -1.0;
                    Vec2 sweet = dartPt + (here - dartPt).unit(1050.0);
                    if (dVec.sq() > 100.0) sweet = dartPt + (dSide * sign * 0.72 + (here - dartPt).unit() * 0.69).unit(1050.0);
                    double needD = (sweet - here).len();
                    double maxReach = double(wait * cf->run_v) + 320.0;
                    if (needD > maxReach || needD < 80.0) continue;
                    Vec2 dir = (sweet - here).unit();
                    consider(dir, A_NONE, {}, wait, u);
                    ++tried;
                }
            }
        }

        // Mid-dash cancel timing options
        if (canCancel && focus >= 0 && nearestDist < 6600.0) {
            int rem = int(o.me().timer - cf->dash_post);
            for (int del = 1; del < rem; ++del) consider({}, A_NONE, {}, del);
        }

        // Recall options (evaluated BEFORE 2-stage beam so busy FFA frames never skip recall!)
        if (isFree && cf->recall && (o.my_dart().st == D_GROUND || o.my_dart().st == D_RISE)) {
            consider({}, A_RECALL);
            if (o.me().st == S_RECALL && o.me().timer < HORIZON - 2) {
                for (int i = 0; i < 32; i += 4) consider(compass[i], A_RECALL);
            }
        }

        // 2-stage bent trajectories for top beam routes (both fast 2-tick micro-sidestep & 4-tick turn!)
        if (!timeUp && canMove && n <= 4 && nearestDist < 9400.0) {
            auto topBeam = beam;
            for (int bi = 0; bi < int(topBeam.size()); ++bi) {
                const CandRoute& r = topBeam[bi];
                if (r.score > -1e15 && r.score > best.score - 18.0) {
                    for (int u = 0; u < 32; u += 4) consider(r.move, r.action, r.aim, -1, -1, 4, compass[u]);
                    if (bi < 3 && !timeUp) {
                        for (int u : {0, 5, 11, 16, 21, 27}) consider(r.move, r.action, r.aim, -1, -1, 2, compass[u]);
                    }
                }
            }
        }

        // Re-aim throw from exact release point of chosen movement!
        if (best.action == A_THROW) {
            Vec2 relPos = simRoute(best).p[size_t(cf->throw_pre)];
            BestShot corr = findBestShot(relPos);
            if (corr.target >= 0) best.aim = corr.dir;
        }

        if (best.action != A_RECALL) {
            out.mx = iround(best.move.x * 1000.0);
            out.my = iround(best.move.y * 1000.0);
        }
        out.act = best.action;
        out.ax = iround(best.aim.x * 1000.0);
        out.ay = iround(best.aim.y * 1000.0);
        prevMove = best.move;
        myHist[now % HIST].act = out;
        return out;
    }
};

}  // namespace

DART_MAIN(Bot)
