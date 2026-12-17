# 실행: streamlit run app.py   (missing_child_mc_local.py와 같은 폴더에 두세요)
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from missing_child_mc_local import simulate, draw_terrain, X, Y, SIZE, CELL, WATER, T

st.set_page_config(page_title="실종 아동 위치 확률 지도", layout="wide")
st.title("실종 아동 위치 확률 지도 (몬테카를로)")
st.caption("가상의 10km × 10km 지도와 예시용 가정값을 쓰는 데모입니다. 실종 신고는 112 또는 182.")

c1, c2 = st.columns([2, 1])
with c2:
    x0 = st.slider("목격 위치 x (km)", 0.0, 10.0, 2.0, 0.1)
    y0 = st.slider("목격 위치 y (km)", 0.0, 10.0, 2.0, 0.1)
    age = st.slider("나이", 1, 17, 7)
    hours = st.slider("경과 시간 (시간)", 0.5, 12.0, 3.0, 0.5)
    n = st.selectbox("시뮬레이션 횟수", [50_000, 150_000, 400_000], index=1)

if WATER[int(y0 / CELL), int(x0 / CELL)]:
    st.warning("물 위는 목격 위치로 선택할 수 없습니다. 위치를 바꿔 주세요.")
    st.stop()

@st.cache_data
def run(x0, y0, age, hours, n):
    return simulate(x0, y0, age, hours, n, np.random.default_rng(0))

Pm = run(x0, y0, age, hours, n)
o = np.sort(Pm.ravel())[::-1]; c = np.cumsum(o)
lv = [o[np.searchsorted(c, q)] for q in (0.9, 0.5)]
my, mx = np.unravel_index(Pm.argmax(), Pm.shape)

fig, ax = plt.subplots(figsize=(7, 6.5))
im = ax.imshow(np.where(Pm > Pm.max() * 0.005, Pm, np.nan), extent=[0, SIZE, 0, SIZE],
               origin="lower", cmap="YlOrRd")
draw_terrain(ax)
ax.contour(X, Y, Pm, levels=sorted(lv), colors="k", linewidths=[0.8, 1.8])
ax.plot(x0, y0, "b*", ms=18, label=T("목격 위치", "Last seen"))
ax.plot((mx + .5) * CELL, (my + .5) * CELL, "k+", ms=14, mew=2, label=T("최대 확률 지점", "Most likely"))
ax.set_title(T("굵은선=50% 영역, 얇은선=90% 영역", "thick=50%, thin=90%"))
ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)"); ax.legend(loc="upper left", fontsize=8)
plt.colorbar(im, ax=ax, label=T("확률", "Probability"), shrink=.8)
c1.pyplot(fig)

with c2:
    st.metric("50% 영역 면적", f"{(Pm >= lv[1]).sum() * CELL**2:.2f} km²")
    st.metric("90% 영역 면적", f"{(Pm >= lv[0]).sum() * CELL**2:.2f} km²")
    st.metric("최대 확률 지점", f"({(mx+.5)*CELL:.1f}, {(my+.5)*CELL:.1f}) km")
