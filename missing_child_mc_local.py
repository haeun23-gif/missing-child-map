"""
몬테카를로 기반 실종 아동 위치 확률 지도 + 실제 위치와의 차이 분석
입력 변수: 마지막 목격 위치(x,y), 아동 나이, 경과 시간
출력: 확률 지도(PNG), 검증 통계(콘솔 + PNG)

※ 모든 파라미터는 '예시용 가정값'입니다. 실제 운용 시에는 과거 수색 사례
  (예: 실종자 행동 통계 ISRID 등)로 보정(calibration)해야 합니다.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.ndimage import gaussian_filter

# ---------- 폰트 ----------
KR = False
for f in ["Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; KR = True; break
plt.rcParams["axes.unicode_minus"] = False
T = lambda ko, en: ko if KR else en

# ---------- 가상 지도 (10km x 10km, 100m 격자) ----------
SIZE, N = 10.0, 100
CELL = SIZE / N
xs = (np.arange(N) + .5) * CELL
X, Y = np.meshgrid(xs, xs)
ROAD_X, ROAD_Y = 3.0, 3.0           # 도로: 수직(x=3), 수평(y=3)
river_y = 6.0 + 1.2 * np.sin(0.9 * X)
WATER = (np.abs(Y - river_y) < 0.15) & ~(np.abs(X - ROAD_X) < 0.25)  # x=3에 다리
WATER |= ((X - 8) ** 2 + (Y - 2.5) ** 2) < 0.6 ** 2                   # 호수
ROAD_PROX = np.exp(-np.minimum(abs(Y - ROAD_Y), abs(X - ROAD_X)) / 0.3)

# ---------- 나이별 가정 파라미터 ----------
AGES = [2, 5, 8, 12, 15]
D_INF = [0.4, 0.8, 1.2, 2.0, 2.8]     # 충분한 시간 후 중앙 이동거리(km)
TAU   = [2, 2, 2, 2, 2]               # 거리 포화 시간상수(시간)
SIG   = [0.8, 0.8, 0.7, 0.7, 0.7]     # 로그정규 산포
HIDE  = [0.30, 0.20, 0.10, 0.05, 0.02]  # 근처에 숨어 있을 확률
ROADW = [0.5, 1.0, 2.0, 3.0, 4.0]     # 도로 선호 가중치
SPEED = [0.6, 1.0, 1.5, 2.0, 2.5]     # (검증용 실제 이동) 보행속도 km/h
P = lambda arr, age: float(np.interp(age, AGES, arr))


def cell_idx(px, py):
    ix = np.clip((px / CELL).astype(int), 0, N - 1)
    iy = np.clip((py / CELL).astype(int), 0, N - 1)
    return ix, iy


# ---------- 1) 몬테카를로 시뮬레이션 ----------
def simulate(x0, y0, age, hours, n=100_000, rng=None):
    """확률 지도(N x N, 합=1) 반환"""
    rng = rng or np.random.default_rng()
    med = P(D_INF, age) * (1 - np.exp(-hours / P(TAU, age)))
    d = med * rng.lognormal(0, P(SIG, age), n)
    hide = rng.random(n) < P(HIDE, age)
    d[hide] *= 0.15                               # 숨은 아동: 근처에 머무름
    th = rng.uniform(0, 2 * np.pi, n)
    dx, dy = d * np.cos(th), d * np.sin(th)
    px, py = x0 + dx, y0 + dy

    ok = (px >= 0) & (px < SIZE) & (py >= 0) & (py < SIZE)
    w = np.ones(n)
    # 직선 경로상 물을 건너면 확률 대폭 감소 (다리 우회는 근사 무시)
    for f in np.linspace(0.1, 1, 10):
        ix, iy = cell_idx(np.clip(x0 + f * dx, 0, SIZE - 1e-6),
                          np.clip(y0 + f * dy, 0, SIZE - 1e-6))
        w[WATER[iy, ix]] *= 0.3
    ix, iy = cell_idx(np.clip(px, 0, SIZE - 1e-6), np.clip(py, 0, SIZE - 1e-6))
    w *= 1 + P(ROADW, age) * ROAD_PROX[iy, ix]    # 도로 근처 가중
    w[~ok] = 0
    w[WATER[iy, ix]] = 0                          # 물 위에는 존재 불가
    H, _, _ = np.histogram2d(py, px, bins=N, range=[[0, SIZE], [0, SIZE]], weights=w)
    H = gaussian_filter(H, 1.0)
    return H / H.sum()


# ---------- 2) '실제' 위치 생성기 (검증용, 시뮬레이션 모형과 다른 방식) ----------
def true_walk(x0, y0, age, hours, rng):
    """5분 단위 상관 랜덤워크: 정지/휴식, 도로 추종, 물 회피, 무작위 중단"""
    speed, dt = P(SPEED, age), 5 / 60
    pr = P([0.05, 0.1, 0.2, 0.35, 0.5], age)
    steps = int(hours * 12)
    stop = rng.exponential(steps * 0.8 + 1)
    x, y, h = x0, y0, rng.uniform(0, 2 * np.pi)
    path = [(x, y)]
    for s in range(steps):
        if s > stop: break
        if rng.random() < 0.35:
            path.append((x, y)); continue
        if rng.random() < pr:
            dy, dx = ROAD_Y - y, ROAD_X - x
            if abs(dy) < abs(dx):
                h = (np.sign(dy) * np.pi / 2) if abs(dy) > 0.1 else (0 if np.cos(h) >= 0 else np.pi)
            else:
                h = (0 if dx > 0 else np.pi) if abs(dx) > 0.1 else (np.pi / 2 if np.sin(h) >= 0 else -np.pi / 2)
        else:
            h += rng.normal(0, 0.5)
        st = speed * dt * rng.uniform(0.6, 1.2)
        nx, ny = x + st * np.cos(h), y + st * np.sin(h)
        if not (0 <= nx < SIZE and 0 <= ny < SIZE) or WATER[int(ny / CELL), int(nx / CELL)]:
            h += np.pi / 2 + rng.uniform(0, np.pi / 2); continue
        x, y = nx, ny
        path.append((x, y))
    return x, y, np.array(path)


def random_land_point(rng, lo=1.0, hi=9.0):
    while True:
        x, y = rng.uniform(lo, hi, 2)
        if not WATER[int(y / CELL), int(x / CELL)]:
            return x, y


# ---------- 3) 평가 지표 ----------
def evaluate(Pmap, tx, ty):
    ix, iy = cell_idx(np.array([tx]), np.array([ty]))
    ix, iy = ix[0], iy[0]
    order = np.argsort(Pmap.ravel())[::-1]
    cum = np.cumsum(Pmap.ravel()[order])
    rank = np.empty_like(order); rank[order] = np.arange(order.size)
    cum_at = cum[rank[iy * N + ix]]               # 진짜 위치를 포함하는 최소 누적확률
    area_frac = (rank[iy * N + ix] + 1) / Pmap.size  # 그만큼 수색할 때 필요한 면적 비율
    my, mx = np.unravel_index(Pmap.argmax(), Pmap.shape)
    cy, cx = (Pmap * Y).sum(), (Pmap * X).sum()
    return dict(cum=cum_at, area=area_frac,
                err_map=np.hypot((mx + .5) * CELL - tx, (my + .5) * CELL - ty),
                err_cen=np.hypot(cx - tx, cy - ty),
                map_xy=((mx + .5) * CELL, (my + .5) * CELL))


# ---------- 4) 시각화 ----------
def draw_terrain(ax):
    ax.imshow(np.where(WATER, 1, np.nan), extent=[0, SIZE, 0, SIZE], origin="lower",
              cmap="Blues", vmin=0, vmax=1.6, zorder=1)
    ax.axhline(ROAD_Y, c="gray", lw=1.2, ls="--", zorder=2)
    ax.axvline(ROAD_X, c="gray", lw=1.2, ls="--", zorder=2)


def plot_map(Pmap, x0, y0, age, hours, tx, ty, path, fname):
    fig, ax = plt.subplots(figsize=(8, 7))
    m = np.where(Pmap > Pmap.max() * 0.005, Pmap, np.nan)
    im = ax.imshow(m, extent=[0, SIZE, 0, SIZE], origin="lower", cmap="YlOrRd", zorder=0)
    draw_terrain(ax)
    o = np.sort(Pmap.ravel())[::-1]; c = np.cumsum(o)
    lv = [o[np.searchsorted(c, q)] for q in (0.9, 0.5)]
    ax.contour(X, Y, Pmap, levels=sorted(lv), colors=["k", "k"], linewidths=[0.8, 1.6], zorder=3)
    ax.plot(path[:, 0], path[:, 1], c="purple", lw=1, alpha=.7, zorder=4, label=T("실제 이동 경로", "True path"))
    ax.plot(x0, y0, "b*", ms=18, zorder=5, label=T("마지막 목격 위치", "Last seen"))
    ax.plot(tx, ty, "gX", ms=14, mec="k", zorder=5, label=T("실제 위치", "True location"))
    r = evaluate(Pmap, tx, ty)
    ax.plot(*r["map_xy"], "k+", ms=14, mew=2, zorder=5, label=T("확률 최대 지점", "Most likely cell"))
    ax.set_title(T(f"위치 확률 지도 (나이 {age}세, 경과 {hours}시간)\n굵은선=50%, 얇은선=90% 영역",
                   f"Location probability map (age {age}, {hours} h)\nthick=50%, thin=90% region"))
    ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    ax.legend(loc="upper left", fontsize=8); plt.colorbar(im, ax=ax, label=T("확률", "Probability"), shrink=.8)
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)
    return r


def validate(n_scen, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_scen):
        x0, y0 = random_land_point(rng)
        age, hrs = rng.uniform(2, 15), rng.uniform(0.5, 8)
        tx, ty, _ = true_walk(x0, y0, age, hrs, rng)
        r = evaluate(simulate(x0, y0, age, hrs, 40_000, rng), tx, ty)
        r.update(age=age, hours=hrs, travel=np.hypot(tx - x0, ty - y0)); rows.append(r)
    return rows


def plot_validation(rows, fname):
    age = np.array([r["age"] for r in rows]); hrs = np.array([r["hours"] for r in rows])
    cum = np.array([r["cum"] for r in rows]); ec = np.array([r["err_cen"] for r in rows])
    area = np.array([r["area"] for r in rows])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    q = np.linspace(0.05, 1, 20)
    ax[0].plot(q, [(cum <= v).mean() for v in q], "o-", label=T("시뮬레이션 지도", "Simulated"))
    ax[0].plot([0, 1], [0, 1], "k--", label=T("이상적(완전 보정)", "Perfect calibration"))
    ax[0].set(xlabel=T("예측 누적확률 영역", "Predicted probability region"),
              ylabel=T("실제 위치가 포함된 비율", "Fraction containing truth"),
              title=T("보정 곡선 (아래면 과신)", "Calibration (below = overconfident)")); ax[0].legend()
    sc = ax[1].scatter(hrs, ec, c=age, cmap="viridis", s=14)
    ax[1].set(xlabel=T("경과 시간(h)", "Elapsed (h)"), ylabel=T("중심-실제 거리 오차 (km)", "Centroid error (km)"),
              title=T("경과 시간별 오차", "Error vs time")); plt.colorbar(sc, ax=ax[1], label=T("나이", "Age"))
    ax[2].hist(area * 100, bins=25, color="tomato")
    ax[2].set(xlabel=T("진짜 위치를 찾기까지 수색할 면적 (%)", "Area to search before finding truth (%)"),
              ylabel=T("시나리오 수", "Scenarios"), title=T("확률 순 수색 효율", "Search efficiency"))
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


def report(rows):
    print("\n" + T("=== 검증 결과 (합성 '실제' 위치 대비) ===", "=== Validation vs synthetic truth ==="))
    print(f"{'age group':<10}{'n':>4}{'in50%':>8}{'in90%':>8}{'err_cen(km)':>13}{'err_map(km)':>13}{'area(med%)':>12}")
    for lo, hi in [(2, 6), (6, 10), (10, 15.01), (2, 15.01)]:
        s = [r for r in rows if lo <= r["age"] < hi]
        if not s: continue
        print(f"{lo:.0f}-{min(hi,15):.0f}".ljust(10) + f"{len(s):>4}"
              f"{np.mean([r['cum']<=.5 for r in s]):>8.2f}{np.mean([r['cum']<=.9 for r in s]):>8.2f}"
              f"{np.median([r['err_cen'] for r in s]):>13.2f}{np.median([r['err_map'] for r in s]):>13.2f}"
              f"{np.median([r['area'] for r in s])*100:>12.1f}")
    print(T("※ 이상적이라면 in50%≈0.50, in90%≈0.90", "* Ideal: in50%≈0.50, in90%≈0.90"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=2.0); ap.add_argument("--y", type=float, default=2.0)
    ap.add_argument("--age", type=float, default=7); ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--n", type=int, default=200_000); ap.add_argument("--scenarios", type=int, default=300)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    Pm = simulate(a.x, a.y, a.age, a.hours, a.n, rng)
    tx, ty, path = true_walk(a.x, a.y, a.age, a.hours, rng)
    r = plot_map(Pm, a.x, a.y, a.age, a.hours, tx, ty, path, "probability_map.png")
    print(T("[단일 사례]", "[Single case]"),
          f"true=({tx:.2f},{ty:.2f}) km | MAP error={r['err_map']:.2f} km | centroid error={r['err_cen']:.2f} km | "
          f"{T('진짜 위치 포함 최소 확률영역','min region containing truth')}={r['cum']*100:.0f}% | "
          f"{T('수색 면적','search area')}={r['area']*100:.1f}%")
    rows = validate(a.scenarios)
    plot_validation(rows, "validation.png")
    report(rows)
