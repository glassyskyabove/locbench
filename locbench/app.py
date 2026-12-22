"""locbench dashboard -- locator testing / parameter tuning.

ALL data shown is simulated: synthetic array + synthetic sources + modelled
pick noise and channel dropout.  Run with

    streamlit run locbench/app.py        # or the `locbench` console script
"""
from __future__ import annotations

import os
import sys

import streamlit as st


def main():
    """Console entry point: the ``locbench`` command launches this
    dashboard via a streamlit subprocess.

    The dashboard body below must ONLY execute under ``streamlit run``
    (widgets and session_state do not function in bare mode).  This
    module is IMPORTED -- not run -- by the console script, and a plain
    import must not trigger the body either: it used to, and crashed
    with a confusing ``NameError: name 'custom' is not defined`` because
    bare-mode widgets return empty values and ``st.stop()`` is a no-op
    outside a running script runner."""
    import subprocess
    app = os.path.abspath(__file__)
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app,
                              *sys.argv[1:]]))


if __name__ == "__main__":
    # streamlit 以 __name__=='__main__' 执行本文件；裸 python（无运行时）
    # 在此友好退出；被控制台命令导入时整段跳过，只暴露上面的 main()
    if not st.runtime.exists():
        raise SystemExit(
            "\nlocbench 是 streamlit 应用，请用以下任一方式启动：\n"
            "    locbench\n"
            "    streamlit run locbench/app.py\n")

    # ------------------------------------------- dashboard body
    from dataclasses import replace

    import numpy as np
    import pandas as pd

    from aelib import GeigerLocator, RefractionLocator
    from locbench.bayes import FACE_NAMES, bayes_optimize_sensors, face_specs
    from locbench.evaluate import Scenario, run_trials, summarize
    from locbench.plots import (DIST_ROWS, METRIC_LABELS, PARAM_LABELS,
                                SUMMARY_LABELS, TIME_ROWS, display_table,
                                plot_err_hist, plot_layout,
                                plot_metric_vs_param, unit_labels)
    from locbench.plots import close_fig
    from locbench.sweep import parse_values, sweep
    from locbench.synth import (cylinder_grid, cylinder_sources,
                                feature_layout, grid_sources, head_layout,
                                interface_plane, parse_layout,
                                quadrant_layout, random_int_layout,
                                random_sources)

    st.set_page_config(page_title="locbench", page_icon="\U0001F3AF",
                       layout="wide")

    # 滚轮穿透：悬停数字输入框时滚轮强制滚动所在容器，而不是被输入框吞掉
    # （或误改数值）。经同源 iframe 注入到父页面，失败则静默跳过。
    # 同时注入一条 CSS：data-stale="true" 的元素（重跑开始时被标记、要等
    # 本次运行结束才移除的旧元素）在 0.25s 延迟后 0.25s 内溶解并收起——
    # 延迟留给新元素挂载（快速重跑全程无感），溶解避免长计算运行期间
    # 新旧两棵树并排可见（如两行"反演波速"）或瞬间空白闪烁。
    st.iframe("""
    <script>
    try {
      const doc = window.parent.document;
      const sty = doc.createElement("style");
      sty.textContent = `
        @keyframes lb-hide-stale {
          from { opacity: 1; }
          to { opacity: 0; visibility: hidden; display: none; }
        }
        [data-stale="true"] {
          animation: lb-hide-stale .25s ease .25s forwards;
          pointer-events: none !important;
        }`;
      doc.head.appendChild(sty);
      doc.addEventListener("wheel", (e) => {
        const t = e.target;
        if (t && t.tagName === "INPUT" && t.type === "number") {
          if (doc.activeElement === t) t.blur();   // 已聚焦：先失焦防误改值
          e.preventDefault();
          let el = t.parentElement, sc = null;     // 找最近的滚动容器
          while (el && el !== doc.body) {
            if (/(auto|scroll)/.test(getComputedStyle(el).overflowY)) {
              sc = el; break;
            }
            el = el.parentElement;
          }
          if (sc) sc.scrollTop += e.deltaY;
        }
      }, { passive: false, capture: true });
    } catch (err) { /* 沙箱限制时保持原生行为 */ }
    </script>
    """, height=1)

    st.title("locbench — 定位算法测试 / 调参")
    st.caption("所有数据均为数值模拟：合成传感器阵列 + 合成震源 + 模拟拾取噪声 / 丢道。"
               "不含任何实测数据。")

    # ------------------------------------------------------------- sidebar
    with st.sidebar:
        st.header("显示")
        disp_unit = st.radio("距离单位", ["mm", "m"], horizontal=True)
        factor = 1e3 if disp_unit == "mm" else 1.0
        time_unit = st.radio("时间单位", ["ms", "s", "µs", "ns"], horizontal=True)
        tfactor = {"s": 1.0, "ms": 1e3, "µs": 1e6, "ns": 1e9}[time_unit]
        st.header("场景（合成）")
        dim_label = st.radio("维度", ["三维", "二维"])
        is_3d = dim_label == "三维"
        model_label = st.radio(
            "波速模型", ["均质（直线传播）", "组合体（两介质）"])
        is_refr = not model_label.startswith("均质")
        is_comp = model_label.startswith("组合体")
        # 几何模型：均质 = 长方体/圆柱；组合体 = 岩石-岩石（单一平面分界）/
        # 压头-岩石（六面压头与岩石接触，盒面折射）
        if is_3d:
            if is_comp:
                geom_comp = st.radio("几何模型", ["岩石-岩石", "压头-岩石"])
                is_cyl = False
            else:
                geom_comp = None
                is_cyl = st.radio("几何模型", ["长方体", "圆柱"]) == "圆柱"
        else:
            geom_comp = None
            is_cyl = False
        # 进入组合体时，定位算法自动切到"折射路径"；进入压头-岩石时，
        # 传感器布置自动切到"压头"（均只在切换瞬间强制一次，之后用户仍
        # 可自由修改）
        if is_comp and st.session_state.get("model_prev") != "组合体":
            st.session_state["loc_method"] = "折射路径 (locRP)"
        if (is_comp and geom_comp == "压头-岩石"
                and st.session_state.get("geom_prev") != "压头-岩石"):
            st.session_state["place_kind"] = "压头"
        st.session_state["model_prev"] = "组合体" if is_comp else "均质"
        st.session_state["geom_prev"] = (geom_comp if is_comp else "均质")
        sz_unit = st.selectbox("尺寸单位", ["mm", "m"])          # 尺寸与间距共用
        u_sz = 1e-3 if sz_unit == "mm" else 1.0

        def _auto_default(key, default):
            # 默认值跟随（单位/尺寸）联动，用户手动改过后不再跟随
            if key not in st.session_state or st.session_state.get(key + "_auto"):
                st.session_state[key] = default
                st.session_state[key + "_auto"] = True

        def _unset_auto(key):
            st.session_state[key + "_auto"] = False

        s_min, s_max, s_step = ((10.0, 2000.0, 10.0) if sz_unit == "mm"
                                else (0.01, 2.0, 0.01))
        # 尺寸/界面参数容器：两种几何模式下恒存在，容器内部控件增删只
        # 影响容器内的路径，其下所有控件（传感器/震源/定位器等）路径恒定
        # ——切换几何时前端原地更新，不产生残影
        with st.container():
            # 压头-岩石：压头与岩石六面接触，接触面尺寸 = 岩石截面，故只需
            # 压头沿面法向的长度（默认 0.2×最短岩石边，随尺寸联动，改后脱钩）
            head_len_in = None
            if is_comp and geom_comp == "压头-岩石":
                _auto_default("head_len_in", 0.1 / u_sz)       # 基准 100 mm
                head_len_in = st.number_input(
                    "压头长度", s_min, s_max, key="head_len_in", step=s_step,
                    on_change=lambda: _unset_auto("head_len_in"),
                    help="每个压头沿自身面法向的厚度；压头与岩石六个面完全"
                         "接触（接触面尺寸 = 岩石截面），传感器布在压头外表面上")
            if is_cyl:
                _auto_default("cyl_d", 0.05 / u_sz)            # 基准 50 mm
                d_in = st.number_input("试样直径", s_min, s_max, key="cyl_d",
                                       step=s_step,
                                       on_change=lambda: _unset_auto("cyl_d"))
                _auto_default("cyl_h", 0.1 / u_sz)             # 基准 100 mm
                h_in = st.number_input("试样高", s_min, s_max, key="cyl_h",
                                       step=s_step,
                                       on_change=lambda: _unset_auto("cyl_h"))
                lx_in = ly_in = lz_in = d_in        # 占位：下游用 cyl 域
            else:
                _auto_default("size_x", 0.1 / u_sz)                # 基准 100 mm
                lx_in = st.number_input("试样尺寸 x", s_min, s_max, key="size_x",
                                        step=s_step, on_change=lambda: _unset_auto("size_x"))
                _auto_default("size_y", 0.1 / u_sz)
                ly_in = st.number_input("试样尺寸 y", s_min, s_max, key="size_y",
                                        step=s_step, on_change=lambda: _unset_auto("size_y"))
                _auto_default("size_z", (0.1 if (is_comp and geom_comp == "压头-岩石")
                                         else 0.2) / u_sz)  # 基准 200 mm / 压头-岩石 100 mm
                lz_in = (st.number_input("试样尺寸 z", s_min, s_max, key="size_z",
                                         step=s_step,
                                         on_change=lambda: _unset_auto("size_z"))
                         if is_3d else 0.0)
            # 圆柱：轴线过原点沿 z，z∈[0, 高]；长方体：[0, 尺寸]
            if is_cyl:
                cyl = (d_in * u_sz, h_in * u_sz)               # (直径, 高) 米
                lx, ly, lz = cyl[0], cyl[0], cyl[1]            # 包围盒
            else:
                cyl = None
                lx, ly, lz = lx_in * u_sz, ly_in * u_sz, lz_in * u_sz     # -> m
            # 介质 1 边界（米）：整试样盒（组合体的界面初值域/搜索域框架）
            refr_box = ((0.0, 0.0, 0.0), (lx, ly, lz))
            iface = None
            if is_comp and geom_comp == "岩石-岩石":
                phi_i = st.slider(
                    "界面法向方位角（°）", 0, 359, 0, 5,
                    help="法向水平投影的方向：0=+x，90=+y，180=−x，270=−y")
                psi_i = st.slider(
                    "界面法向倾角（°）", -90, 90, 90, 1,
                    help="法向自水平面抬起的角度（正 = 朝 +z 抬）；0°=竖直界面，"
                         "±90°=水平界面（法向 ±z，此时方位角不起作用）。法向"
                         "所指一侧为介质 1（波速 v1）")
                off_max = 0.45 * min(lx_in, ly_in, lz_in)  # 任意取向都确保切过试样
                o_step = 0.5 if sz_unit == "mm" else 0.0005
                # 不用 _auto_default：默认是常数 0，无需随尺寸/单位联动；且
                # 该机制要求 on_change 解钩，漏配会把用户拖动的值在每次重跑
                # 时重置回默认（"界面偏移无效总回 0"的根源）。无 key 时控件
                # 标识随标签（含单位）/量程变化，改尺寸或切单位自动回 0，
                # 恰好避免旧值带错量纲
                off_i = st.slider(
                    f"界面偏移 ({sz_unit})", -off_max, off_max, 0.0,
                    step=o_step,
                    help="界面沿法向离开试样中心的距离；正 = 朝法向所指一侧"
                         "（介质 1 / v1 一侧）平移。范围为 ±0.45×最短边，保证"
                         "界面始终切过试样") * u_sz
                iface = interface_plane((lx, ly, lz), phi_i, psi_i, off_i)
        # 定位算法单选框在侧栏更下方才创建，但用户改动后 session_state
        # 在本次重跑一开始就已更新——提前读它，布置选项就能跟随方法联动
        is_rp_now = str(st.session_state.get("loc_method", "Geiger")
                        ).startswith("折射")
        place_opts = ["几何特征", "随机", "自定义"]
        if is_3d and (is_refr or is_rp_now) and not is_cyl:
            place_opts.append("压头")
        if is_3d and not is_cyl:
            place_opts.append("贝叶斯优化")
        if ("贝叶斯优化" not in place_opts
                and st.session_state.get("place_kind") == "贝叶斯优化"):
            st.session_state["place_kind"] = "几何特征"
        place_label = st.radio("传感器布置", place_opts, key="place_kind")
        kind = f"{'3d' if is_3d else '2d'}-" + {"几何特征": "feature",
                                                "随机": "random",
                                                "自定义": "custom",
                                                "压头": "head",
                                                "贝叶斯优化": "bayes"}[place_label]
        bo_faces = None
        bo_n = None
        bo_diam_m = None
        bo_edge_m = None
        bo_space_m = None
        bo_iters = None
        bo_n_init = None
        # 传感器布置子块容器：恒存在，内部随布置方式增删不影响下方路径
        with st.container():
            n_wanted = st.slider("传感器数", 4, 32, 8) if place_label == "随机" else 0

            def _fmt_layout(m_pts):
                """米制坐标 -> 文本（按显示单位换算，整数值不带小数点）。"""
                lines = []
                for p in m_pts:
                    cells = []
                    for v in p:
                        d = v * factor
                        cells.append(str(int(round(d))) if abs(d - round(d)) < 1e-9
                                     else f"{d:.6g}")
                    lines.append(",".join(cells))
                return "\n".join(lines)

            if place_label == "几何特征":
                if is_cyl:
                    # 圆柱：几何特征只有象限点一种
                    n_layers = st.number_input(
                        "象限点层数", 1, 8, 2,
                        help="圆柱侧面四个象限方位（+x/+y/−x/−y）各 1 个传感器"
                             "为一层：1 层 = 半高单层；2 层及以上沿试样高均分"
                             "且含底、顶两端面，共 4n 个")
                    seed_gen = st.session_state.get("seed", 0)
                    st.session_state["layout_text"] = _fmt_layout(
                        quadrant_layout(lx, lz, n_layers=int(n_layers),
                                        seed=seed_gen).values())
                    st.caption(f"象限点 = 圆柱侧面四个象限方位（±x/±y）× "
                               f"{int(n_layers)} 层，共 {4 * int(n_layers)} 个，"
                               f"轴线沿 z 过原点")
                else:
                    n_edges = 4 if is_3d else 2               # 每个边特征覆盖的边数
                    edge_names = ["横边", "纵边", "垂边"][: 3 if is_3d else 2]
                    face_names = ["侧面", "正面", "顶面"] if is_3d else []
                    ecols = st.columns(len(edge_names))          # 边一行
                    on = {f: ecols[i].checkbox(f, value=False)
                          for i, f in enumerate(edge_names)}
                    if face_names:
                        fcols = st.columns(len(face_names))      # 面一行
                        for i, f in enumerate(face_names):
                            on[f] = fcols[i].checkbox(f, value=False)
                    on["顶点"] = st.checkbox("顶点", value=True)
                    edge_n = {}
                    for f in ("横边", "纵边", "垂边"):
                        if on.get(f):
                            edge_n[f] = st.number_input(
                                f"{f}等分点数（每条边）", 1, 32, 4,
                                help=f"与{f[0]}轴平行的边共 {n_edges} 条，每条边"
                                     " n+1 等分取 n 个内部等分点（不含端点角点）")
                    faces = [f for f in on if on[f] and f not in edge_n
                             and f != "顶点"]
                    st.session_state["layout_text"] = _fmt_layout(
                        feature_layout((lx, ly, lz) if is_3d else (lx, ly),
                                       edges=edge_n, faces=faces,
                                       vertices=on.get("顶点", False)).values())
                    st.caption(f"横边/纵边/垂边 = 与 x/y/z 平行的全部"
                               f"{'4' if is_3d else '2'}条边；侧面/正面/顶面 = "
                               f"以 x/y/z 为法向的两个面（各取面心）；顶点 = "
                               f"全部{'8' if is_3d else '4'}个角点")
            elif place_label == "随机":
                ext_mm = ((int(round(lx * 1e3)), int(round(ly * 1e3)),
                           int(round(lz * 1e3))) if is_3d else
                          (int(round(lx * 1e3)), int(round(ly * 1e3))))
                # 随机种子控件在侧栏更下方：先读 session_state（首跑用默认 0）
                seed_gen = st.session_state.get("seed", 0)
                rand = random_int_layout(n_wanted, extent=ext_mm, seed=seed_gen)
                st.session_state["layout_text"] = _fmt_layout(
                    tuple(v * 1e-3 for v in p) for p in rand.values())
            elif place_label == "压头":
                n_per_face = st.number_input("每个压头（面）传感器数", 1, 8, 2,
                                             help="试样盒六个面外各布 n 个传感器"
                                                  "（面内随机位置），共 6n 个")
                if is_comp and geom_comp == "压头-岩石":
                    head_off_in = head_len_in   # 压头与岩石六面接触：外距=压头长度
                    off_note = f"压头-岩石几何：传感器布在压头外表面（距岩石面 = 压头长度 {head_len_in:g} {sz_unit}）"
                else:
                    o_min, o_max, o_step = ((0.5, 100.0, 0.5) if sz_unit == "mm"
                                            else (0.0005, 0.1, 0.0005))
                    _auto_default("head_off_in", round(0.2 * min(lx_in, ly_in,
                                                                 lz_in), 9))
                    head_off_in = st.number_input(
                        "压头外距", o_min, o_max, key="head_off_in", step=o_step,
                        on_change=lambda: _unset_auto("head_off_in"),
                        help=f"传感器离试样面的垂直距离（当前单位 {sz_unit}）；"
                             "默认 0.2×最短边。偏距越大（论文 5–50 mm 不等），压头"
                             "段走时差异越大，v₁ 反演越可分辨；全部传感器小偏距"
                             "且速度对比度大时，v₁-位置权衡会病态（折射法误差与"
                             "Geiger 相当甚至更差）")
                    off_note = f"压头外距 {head_off_in:g} {sz_unit}"
                # 随机种子控件在侧栏更下方：先读 session_state（首跑用默认 0）
                seed_gen = st.session_state.get("seed", 0)
                st.session_state["layout_text"] = _fmt_layout(
                    head_layout((lx, ly, lz), per_face=int(n_per_face),
                                offset=head_off_in * u_sz, seed=seed_gen).values())
                st.caption(f"压头布置 = 六个面（±x/±y/±z）各 {int(n_per_face)} 个"
                           f"传感器，共 {6 * int(n_per_face)} 个，全部在试样盒外"
                           f"（{off_note}）")
            elif place_label == "贝叶斯优化":
                fcols = st.columns(3)
                bo_faces = [name for i, name in enumerate(FACE_NAMES)
                            if fcols[i % 3].checkbox(
                                name, value=True, key=f"bo_face_{i}")]
                st.caption(
                    "可布置区域 = 勾选的试样外表面；正面/背面 = y=0/y=Ly，"
                    "左侧/右侧 = x=0/x=Lx，底面/顶面 = z=0/z=Lz；圆心离棱边 "
                    "≥ 边界距离，传感器中心距 ≥ 传感器间距")
                if "bo_n_txt" not in st.session_state:
                    st.session_state["bo_n_txt"] = "8"
                bo_n_txt = st.text_input("传感器数量", key="bo_n_txt")
                _auto_default("bo_diam_txt", f"{0.01 / u_sz:g}")
                bo_diam_txt = st.text_input(
                    f"传感器直径 ({sz_unit})", key="bo_diam_txt",
                    on_change=lambda: _unset_auto("bo_diam_txt"))
                _auto_default("bo_edge_txt", f"{0.015 / u_sz:g}")
                bo_edge_txt = st.text_input(
                    f"边界距离 ({sz_unit})", key="bo_edge_txt",
                    on_change=lambda: _unset_auto("bo_edge_txt"),
                    help="传感器圆心离试样棱边的最小距离（默认 1.5×直径）")
                _auto_default("bo_space_txt", f"{0.01 / u_sz:g}")
                bo_space_txt = st.text_input(
                    f"传感器间距 ({sz_unit})", key="bo_space_txt",
                    on_change=lambda: _unset_auto("bo_space_txt"),
                    help="任意两传感器中心的最小距离（默认 1×直径）")
                if "bo_init_txt" not in st.session_state:
                    st.session_state["bo_init_txt"] = "8"
                bo_init_txt = st.text_input(
                    "初始化数量", key="bo_init_txt",
                    help="贝叶斯迭代前的初始可行布置采样次数（至少 2）")
                if "bo_iter_txt" not in st.session_state:
                    st.session_state["bo_iter_txt"] = "10"
                bo_iter_txt = st.text_input("迭代次数", key="bo_iter_txt")

                def _bo_int(text, label, minimum):
                    try:
                        val = int(str(text).strip())
                    except ValueError:
                        st.error(f"{label}必须为正整数，当前：{text!r}")
                        st.stop()
                    if val < minimum:
                        st.error(f"{label}至少为 {minimum}，当前 {val}")
                        st.stop()
                    return val

                def _bo_float(text, label):
                    try:
                        val = float(str(text).strip().replace("，", ","))
                    except ValueError:
                        st.error(f"{label}必须为数字，当前：{text!r}")
                        st.stop()
                    if not np.isfinite(val) or val <= 0:
                        st.error(f"{label}必须为正数，当前：{text!r}")
                        st.stop()
                    return val

                bo_n = _bo_int(bo_n_txt, "传感器数量", 5 if is_rp_now else 4)
                bo_n_init = _bo_int(bo_init_txt, "初始化数量", 2)
                bo_iters = _bo_int(bo_iter_txt, "迭代次数", 1)
                bo_diam_m = _bo_float(bo_diam_txt, "传感器直径") * u_sz
                bo_edge_m = _bo_float(bo_edge_txt, "边界距离") * u_sz
                bo_space_m = _bo_float(bo_space_txt, "传感器间距") * u_sz
                if not bo_faces:
                    st.error("贝叶斯优化至少需要勾选一个可布置面")
                    st.stop()
                try:
                    face_specs((lx, ly, lz), bo_faces, bo_edge_m)
                except ValueError as exc:
                    st.error(f"贝叶斯优化参数有误：{exc}")
                    st.stop()
                # 上一次优化结果若与当前界面参数一致，直接填回最优坐标
                bo_res_ui = st.session_state.get("bo_result")
                bo_ui_sig = (tuple(bo_faces), int(bo_n), float(bo_diam_m),
                             float(bo_edge_m), float(bo_space_m),
                             int(bo_n_init), int(bo_iters),
                             float(lx), float(ly), float(lz))
                if (bo_res_ui is not None
                        and bo_res_ui.get("ui_sig") == bo_ui_sig):
                    if bo_res_ui.get("aborted"):
                        st.error(f"贝叶斯优化中止：{bo_res_ui['aborted']}")
                    if bo_res_ui.get("best_sensors"):
                        st.session_state["layout_text"] = _fmt_layout(
                            bo_res_ui["best_sensors"].values())
                        st.caption(
                            f"最优 RMSE = "
                            f"{bo_res_ui['best_value'] * factor:.4g} "
                            f"{disp_unit}（评价 {bo_res_ui['n_evals']} 次）")
            elif "layout_text" not in st.session_state:
                ex = ([(0, 0, 0), (100, 0, 0), (0, 100, 0), (100, 100, 0), (50, 50, 100)]
                      if is_3d else [(0, 0), (100, 0), (0, 100), (100, 100)])
                st.session_state["layout_text"] = _fmt_layout(
                    tuple(v * 1e-3 for v in p) for p in ex)

        custom_txt = st.text_area(
            "传感器坐标（每行一个，逗号分隔）", key="layout_text", height=140,
            disabled=place_label != "自定义",
            help=f"每行一个传感器：{'x,y,z' if is_3d else 'x,y'}；单位与显示单位"
                 f"一致（当前 {disp_unit}）；支持 # 注释行。几何特征/随机/压头/"
                 f"贝叶斯优化/组合体模式显示生成的坐标（不可编辑），切到\"自定义\""
                 f"可在此基础上修改")
        try:
            custom = parse_layout(custom_txt, n_components=3 if is_3d else 2,
                                  to_m=1.0 / factor)
        except ValueError as exc:
            st.error(f"传感器坐标有误：{exc}")
            st.stop()
        n_sensors = len(custom)
        min_needed = 4 if is_3d else 3            # x,y[,z],t0 -> 最低通道数
        if n_sensors < min_needed:
            st.warning(f"当前仅 {n_sensors} 个传感器，{'三维' if is_3d else '二维'}"
                       f"定位至少需要 {min_needed} 个通道，请多选几项几何特征或"
                       f"增加等分点数")
        custom_key = tuple(sorted(custom.items()))

        # 两介质几何预检：岩石-岩石（单一平面分界）下任何位置的传感器都
        # 必属一个介质，无几何限制；压头-岩石与"均质正演 + 折射定位器"
        # 走 aelib 盒面模式，要求传感器恰在 0 或 1 个轴向上处于岩石盒外
        # （即装在其中一个介质上）。提前判掉并给中文引导
        def _head_problem():
            if not is_3d:
                return "两介质定位为三维布置，当前维度为二维"
            if is_comp and geom_comp == "岩石-岩石":
                return None        # 平面界面：每个传感器必属一个介质
            lo, hi = (np.asarray(b, dtype=float) for b in refr_box)
            for p in np.asarray(list(custom.values()), dtype=float):
                out = [a for a in range(3) if p[a] < lo[a] or p[a] > hi[a]]
                if len(out) > 1:
                    disp = ", ".join(f"{v * factor:.6g}" for v in p)
                    if is_comp:
                        return (f"首个不满足的传感器（{disp_unit}）：({disp}) "
                                f"同时在 {len(out)} 个轴向上处于岩石盒外"
                                "——压头-岩石几何要求传感器装在压头上"
                                "（恰在一个轴向上出界）；改用\"岩石-岩石\""
                                "几何则任意布置均可")
                    return (f"首个不满足的传感器（{disp_unit}）：({disp}) 同时"
                            f"在 {len(out)} 个轴向上处于试样盒外——均质正演下"
                            "折射定位器按盒面分介质，传感器须装在介质上"
                            "（盒内/盒面或恰在一个轴向上出界）；改用\"组合体\""
                            "正演则任意布置均可")
            return None

        if (is_refr or is_rp_now):
            heads_problem = _head_problem()
            if heads_problem:
                st.warning(f"折射{'正演' if is_refr else '定位器'}注意："
                           f"{heads_problem}")
        source_mode = st.radio("震源布置", ["随机震源", "网格震源"], index=1)
        # 震源布置子块容器：恒存在，随机/网格两种方式控件数不同也不影响下方
        with st.container():
            if source_mode == "随机震源":
                n_sources = st.slider("震源数", 1, 50, 10)
                grid_d_in = (0.0, 0.0, 0.0)
            else:
                d_min, d_max, d_step = ((0.5, 2000.0, 1.0) if sz_unit == "mm"
                                        else (0.0005, 2.0, 0.001))

                def _spacing(label, size_in, key):
                    # 默认 = 尺寸/5（当前单位）；联动规则同尺寸输入
                    _auto_default(key, round(size_in / 5.0, 9))
                    return st.number_input(label, d_min, d_max, key=key, step=d_step,
                                           on_change=lambda k=key: _unset_auto(k))

                dx_in = _spacing("网格间距 x", lx_in, "grid_dx")
                dy_in = _spacing("网格间距 y", ly_in, "grid_dy")
                dz_in = (_spacing("网格间距 z", lz_in, "grid_dz") if is_3d else 0.0)
                n_sources = 0
                if is_cyl:
                    # 圆柱：包围盒格心过滤到圆盘内，格数取实际保留数
                    n_cyl = len(cylinder_grid(
                        lx, lz, (dx_in * u_sz, dy_in * u_sz, dz_in * u_sz)))
                    st.caption(f"圆柱内格心布源（包围盒格心过滤到圆盘内）："
                               f"{n_cyl} 个震源")
                else:
                    spans = (lx, ly, lz) if is_3d else (lx, ly)
                    d_ins = (dx_in, dy_in, dz_in) if is_3d else (dx_in, dy_in)
                    counts = [max(1, int(round(s / (d * u_sz))))
                              for s, d in zip(spans, d_ins)]
                    st.caption(f"格数 ≈ {'×'.join(map(str, counts))} = "
                               f"{int(np.prod(counts))} 个震源（格心布源，不含边界）")
                grid_d_in = (dx_in, dy_in, dz_in)
        repeats = st.slider("震源重复次数", 1, 20, 1)
        seed = st.number_input("随机种子", 0, 1_000_000, key="seed")
        st.subheader("到时误差模拟")
        fs_unit = st.selectbox("采样率单位", ["MHz", "kHz"])
        f_fs = 1e6 if fs_unit == "MHz" else 1e3
        fs_min, fs_max, fs_step = ((0.0, 200.0, 1.0) if fs_unit == "MHz"
                                   else (0.0, 200_000.0, 100.0))
        _auto_default("fs_in", 10.0)                      # 默认 10 MHz
        fs_in = st.number_input("采样率", fs_min, fs_max, key="fs_in",
                                step=fs_step,
                                on_change=lambda: _unset_auto("fs_in"),
                                help="到时按采样周期 1/fs 量化（模拟仪器时间分"
                                     "辨率，如 10 MHz → 0.1 µs）；0 = 连续不量化")
        fs_hz = fs_in * f_fs
        err_unit = st.selectbox("误差单位", ["µs", "ms"])
        f_err = 1e-6 if err_unit == "µs" else 1e-3
        _auto_default("sigma_in", 0.0)                     # 默认无噪声
        sigma_in = st.slider("到时误差 σ", 0.0, 6e-6 / f_err, key="sigma_in",
                             step=0.1e-6 / f_err,
                             on_change=lambda: _unset_auto("sigma_in"))
        sigma_s = sigma_in * f_err
        drop_p = st.slider("丢道概率", 0.0, 0.5, 0.0, 0.01,
                           help="每个事件对每个通道独立抽一个 [0,1) 均匀随机数，"
                                "小于该值则此通道在此事件中被丢弃")
        v_true = st.number_input(
"真实波速 (m/s)", 100.0, 10000.0, 5300.0, 100.0)
        # v2 输入容器：恒存在（均质时不渲染内部控件），不影响下方路径
        with st.container():
            v2_true = 0.0
            if is_refr:
                v2_true = st.number_input(
                    "波速 v2 (m/s)", 100.0, 10000.0, 5605.0, 100.0)

        st.header("定位器")
        method_label = st.radio(
            "定位算法", ["Geiger", "折射路径 (locRP)"], key="loc_method")
        is_rp = method_label.startswith("折射")
        # 定位器参数容器：恒存在。岩石-岩石/压头-岩石下折射参数序列完全
        # 相同 -> 原地更新；Geiger<->折射切换的重构也被限制在容器内部
        with st.container():
            if is_rp:
                # 定位器波速默认 = 真值（v₁ 初值跟真实波速、v₂ 跟场景 v₂），
                # 随真值联动；手动改过后脱钩
                _auto_default("rp_v1", v_true)
                v_used = st.number_input(
                    "波速 v1 (m/s)", 100.0, 10000.0, key="rp_v1",
                    step=100.0, on_change=lambda: _unset_auto("rp_v1"))
                _auto_default("rp_v2", v2_true if is_refr else v_true)
                v2_used = st.number_input(
                    "波速 v2 (m/s)", 100.0, 10000.0, key="rp_v2",
                    step=100.0, on_change=lambda: _unset_auto("rp_v2"))
                grid_size = st.slider(
                    "初值点个数（grid size）", 1, 64, 4,
                    help="初值网格每条轴的格点【数】，在试样盒内等分取点且含"
                         "边界；1 = 只用试样中心")
                st.caption(f"初值点 = {'×'.join([str(grid_size)] * 3)}"
                           f" = {grid_size ** 3} 个候选点（试样盒内三维网格搜索）")
                margin = st.slider(
                    "外延比例（margin）", 0.0, 0.5, 0.0, 0.01,
                    help="扩大初值搜索区域，外延尺寸=外延比例*试样尺寸")
                max_iter = st.number_input("迭代上限（max_iter）", 5, 500, 60, 5)
                tol = st.number_input(
                    "收敛判据 tol (m)", 0.0, 1e-3, 1e-5, step=1e-7,
                    format="%.1e",
                    help="Σ|Δx|+|Δy|+|Δz| < tol 即收敛")
                inv_c1, inv_c2 = st.columns(2)
                if is_comp and geom_comp == "岩石-岩石":
                    # 平面模式：两个波速都可反演（二元列表）
                    inv1 = inv_c1.checkbox("反演波速 v1", False, key="est_v1")
                    inv2 = inv_c2.checkbox("反演波速 v2", False, key="est_v2")
                    estimate_velocity = [inv1, inv2]
                else:
                    # 盒面模式：v2 恒为已知（禁用其复选框，保持控件结构不变，
                    # 避免前端在布局切换时留下僵尸元素）
                    inv1 = inv_c1.checkbox("反演波速 v1", True, key="est_v1")
                    inv2 = inv_c2.checkbox("反演波速 v2", False, key="est_v2",
                                           disabled=True)
                    estimate_velocity = inv1
            else:
                _auto_default("g_v", v_true)               # 采用波速默认 = 真值
                v_used = st.number_input("采用波速 (m/s)", 100.0, 10000.0,
                                         key="g_v", step=100.0,
                                         on_change=lambda: _unset_auto("g_v"))
                grid_size = st.slider("初值点个数（grid size）", 1, 64, 4,
                                      help="初值网格每条轴的格点【数】，等分取点且含"
                                           "边界")
                st.caption(f"初值点 = {'×'.join([str(grid_size)] * (3 if is_3d else 2))}"
                           f" = {grid_size ** (3 if is_3d else 2)} 个候选点"
                           f"（{'三维' if is_3d else '二维'}网格搜索）")
                margin = st.slider("外延比例（margin）", 0.0, 0.5, 0.0, 0.01,
                                   help="扩大初值搜索区域，外延尺寸=外延比例*试样尺寸")
                max_iter = st.number_input("迭代上限（max_iter）", 5, 500, 60, 5)
                # 默认 = 1/fs（一个采样周期，与 aelib v0.9.39 的默认语义一致）；
                # 未手动改过 tol 时随采样率联动，改过即脱钩；fs=0 回退 1e-6
                _auto_default("tol_in", 1.0 / fs_hz if fs_hz > 0 else 1e-6)
                tol = st.number_input("收敛判据 tol (s)", 0.0, 1e-3, key="tol_in",
                                      step=1e-7, format="%.1e",
                                      on_change=lambda: _unset_auto("tol_in"),
                                      help="加权残差 RMS 改善量 < tol 即收敛")
                damping = st.checkbox("LM 阻尼", True)
                est_v = st.checkbox("联合反演速度", False)
                estimate_velocity = est_v

    box3 = refr_box          # 介质 1 边界（米）：折射界面/折射初值域
    SCENARIO_KEY = ("scenario", kind, n_sensors, lx, ly, lz, custom_key,
                    source_mode, n_sources,
                    tuple(d * u_sz for d in grid_d_in), repeats,
                    seed, sigma_s, drop_p, fs_hz, v_true,
                    "refraction" if is_refr else "homogeneous",
                    (v2_true if is_refr else 0.0),
                    tuple(map(tuple, box3)), iface, cyl,
                    (geom_comp if is_comp else None),
                    (head_len_in if is_comp and geom_comp == "压头-岩石"
                     else None))
    if is_rp:
        PARAMS = dict(v1=v_used, v2=v2_used,
                      estimate_velocity=estimate_velocity,
                      grid_size=int(grid_size), margin=margin,
                      max_iter=int(max_iter), tol=tol)
    else:
        PARAMS = dict(velocity=v_used, grid_size=grid_size, margin=margin,
                      max_iter=int(max_iter), tol=tol,
                      damping=damping, estimate_velocity=est_v)


    def locator_kwargs(scenario_key, params, exclude=None, refr=None):
        """Locator constructor kwargs: user params plus per-method extras --
        ``mode='2d'`` for 2-D Geiger layouts (pure 2-D sensor coordinates
        need no fixed axis); ``box`` (specimen bounds, metres) for the
        refraction locator."""
        if refr is None:
            refr = is_rp                     # default: the selected method
        kw = dict(params)
        if exclude:
            kw.pop(exclude, None)            # a swept param must not repeat
        if refr:
            kw.update(bounds=box3)              # 介质 1 边界 = 搜索域（米）
            if is_comp and geom_comp == "岩石-岩石":
                kw.update(interface=iface)   # 单一平面分界（任意取向）
            # 压头-岩石：不传 interface -> aelib 盒面模式（6 面折射）
        elif scenario_key[1].startswith("2d"):
            kw.update(mode="2d")
        return kw


    @st.cache_data(show_spinner="生成合成场景…")
    def make_scenario(scenario_key):
        (_, kind, n_sensors, lx, ly, lz, custom_key, source_mode, n_sources,
         spacing, repeats, seed, sigma, drop_p, fs, v_true, model,
         head_v, refr_b, iface_k, cyl, geom_c, head_len) = scenario_key
        sensors = dict(custom_key)          # the text box is the single source
        dim = 3 if kind.startswith("3d") else 2
        if cyl is not None:
            # 圆柱试样：轴线过原点沿 z，震源域 = 圆柱内（x²+y²<R²）
            d_c, h_c = cyl
            if source_mode.startswith("网格"):
                sources = cylinder_grid(d_c, h_c, spacing=spacing)
            else:
                sources = cylinder_sources(n_sources, d_c, h_c, seed=seed + 1)
        else:
            # 震源域 = 整个试样盒 [0, size]（组合体的震源可在任一块内），与
            # 传感器包围盒解耦（部分布置如单边传感器阵列的包围盒会退化成
            # 线/点，不能拿来布源）
            box = (((0.0, 0.0, 0.0), (lx, ly, lz)) if dim == 3
                   else ((0.0, 0.0), (lx, ly)))
            if source_mode.startswith("网格"):
                sources = grid_sources(spacing=tuple(spacing[:dim]), box=box)
            else:
                sources = random_sources(n_sources, box=box, seed=seed + 1)
        return Scenario(sensors=sensors, sources=sources, velocity=v_true,
                        sigma=sigma, drop_p=drop_p, fs=fs,
                        seed=seed + 2, repeats=repeats,
                        model=model, v2=head_v,
                        box=(refr_b if model == "refraction" else None),
                        interface=iface_k)


    @st.cache_data(show_spinner="定位试验运行中…")
    def run_trials_cached(scenario_key, method, params):
        sc = make_scenario(scenario_key)
        kw = locator_kwargs(scenario_key, params,
                            refr=method.startswith("折射"))
        cls = RefractionLocator if method.startswith("折射") else GeigerLocator
        return run_trials(cls(sc.sensors, **kw), sc)


    def _bo_history_frame(history, unit, unit_factor):
        h = pd.DataFrame(history)
        if h.empty:
            return h
        for col in ("rmse", "best"):
            if col in h:
                h[col] = h[col] * unit_factor
        return h.rename(columns={
            "eval": "评价序号", "phase": "阶段",
            "rmse": f"定位误差 RMSE ({unit})",
            "best": f"当前最优 RMSE ({unit})",
            "error": "说明"})


    def run_bo(base_scenario_key, method, params, dims, faces,
               n_sensors, edge_margin, min_spacing, n_iter, seed_bo,
               progress=None, n_init=None):
        sc = make_scenario(base_scenario_key)
        kw = locator_kwargs(base_scenario_key, params,
                            refr=method.startswith("折射"))
        cls = RefractionLocator if method.startswith("折射") else GeigerLocator

        def objective(sensors):
            df = run_trials(cls(sensors, **kw), replace(sc, sensors=sensors))
            bad = df["err"].isna()
            if bad.any():
                first = df[bad].iloc[0]
                reasons = [str(x) for x in
                           df.loc[bad, "failure"].dropna().unique()[:3]]
                raise RuntimeError(
                    f"第 {int(first['source']) + 1} 个震源、第 "
                    f"{int(first['repeat']) + 1} 次重复没有定位结果"
                    + ("：" + "；".join(reasons) if reasons else ""))

            return float(np.sqrt(np.mean(df["err"].to_numpy() ** 2)))

        return bayes_optimize_sensors(
            dims=dims, faces=faces, n_sensors=int(n_sensors),
            n_iter=int(n_iter), objective=objective,
            edge_margin=float(edge_margin), min_spacing=float(min_spacing),
            seed=int(seed_bo), progress=progress, n_init=n_init)


    if place_label == "贝叶斯优化":
        base_key = list(SCENARIO_KEY)
        base_key[2] = 0            # sensor count placeholder (layout-independent)
        base_key[6] = ()           # sensor coordinates placeholder
        base_key = tuple(base_key)
        params_key = tuple(sorted((k, repr(v)) for k, v in PARAMS.items()))
        bo_full_key = (base_key, method_label, params_key, tuple(bo_faces),
                       int(bo_n), float(bo_diam_m), float(bo_edge_m),
                       float(bo_space_m), int(bo_n_init), int(bo_iters),
                       int(seed))
        if st.session_state.get("bo_full_key") != bo_full_key:
            live_title = st.empty()
            live_bar = st.empty()
            live_table = st.empty()
            planned = int(bo_n_init) + int(bo_iters)
            live_title.markdown(
                f"**贝叶斯优化运行中…**（0 / {planned} 次评价）")
            live_bar.progress(0.0)

            def _bo_progress(snap):
                total = max(int(snap.get("total") or planned), 1)
                k = int(snap["n_attempts"])
                live_title.markdown(
                    f"**贝叶斯优化运行中…**（第 {k} / {total} 次评价）")
                live_bar.progress(min(k / total, 1.0))
                live_table.dataframe(
                    _bo_history_frame(snap["history"], disp_unit, factor))

            try:
                bo_result = run_bo(
                    base_key, method_label, PARAMS,
                    (float(lx), float(ly), float(lz)), tuple(bo_faces),
                    int(bo_n), float(bo_edge_m), float(bo_space_m),
                    int(bo_iters), int(seed),
                    progress=_bo_progress, n_init=int(bo_n_init))
            except Exception as exc:
                live_title.empty()
                live_bar.empty()
                live_table.empty()
                st.error(f"贝叶斯优化无法进行：{exc}")
                st.stop()
            bo_result["ui_sig"] = (tuple(bo_faces), int(bo_n),
                                   float(bo_diam_m), float(bo_edge_m),
                                   float(bo_space_m), int(bo_n_init),
                                   int(bo_iters), float(lx), float(ly),
                                   float(lz))
            st.session_state["bo_result"] = bo_result
            st.session_state["bo_full_key"] = bo_full_key
            st.rerun()
        bo_now = st.session_state.get("bo_result")
        if bo_now is not None and not bo_now.get("best_sensors"):
            if not bo_now.get("aborted"):
                st.error("贝叶斯优化没有产生可行结果")
            st.stop()


    # ------------------------------------------------------- tab 1: results
    # 折射定位器的几何闸门：组合体（平面分界）无传感器位置限制，仅二维
    # 不可用；均质正演组合走盒面模式，两轴出界的传感器给中文引导
    if (is_refr or is_rp) and _head_problem():
        st.error(f"折射{'正演' if is_refr else '定位器'}无法运行：{_head_problem()}。"
                 "可切到\"组合体\"正演（任意布置均可），或修改传感器坐标")
        st.stop()

    tab_result, tab_sweep = st.tabs(["场景与结果", "参数敏感性"])

    with tab_result:
        try:
            df = run_trials_cached(SCENARIO_KEY, method_label, PARAMS)
        except Exception as exc:            # e.g. degenerate (collinear) layout
            st.error(f"定位无法进行：{exc}")
            st.stop()
        s = summarize(df)
        c = st.columns(7)
        c[0].metric(f"定位误差中位 ({disp_unit})", f"{s.err_median * factor:.2f}")
        c[1].metric(f"定位误差均值 ({disp_unit})", f"{s.err_mean * factor:.2f}")
        c[2].metric(f"误差 p95 ({disp_unit})", f"{s.err_p95 * factor:.2f}")
        c[3].metric("收敛率", f"{s.converged_rate * 100:.0f}%")
        c[4].metric(f"残差 rms 中位 ({time_unit})",
                    f"{s.rms_median * tfactor:.3g}")
        c[5].metric("平均迭代", f"{s.iter_mean:.1f}")
        c[6].metric("平均耗时 (ms)", f"{s.runtime_ms_mean:.2f}")
        if s.failures:
            st.warning(f"{s.failures} 个试验定位失败（通道过少等），详见表格 failure 列。")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("定位结果（红=定位，绿=真值，黑=传感器"
                         + ("，蓝面=两介质界面"
                            if is_comp and geom_comp == "岩石-岩石" else "")
                         + ("，浅蓝=压头"
                            if is_comp and geom_comp == "压头-岩石" else "")
                         + "）")
            sc = make_scenario(SCENARIO_KEY)
            located = np.full_like(np.asarray(sc.sources, dtype=float), np.nan)
            for r in df[df["err"].notna()].itertuples():
                located[int(r.source)] = r.coords
            fig = plot_layout(sc.sensors, sc.sources, located,
                              unit=disp_unit, factor=factor,
                              interface=((iface[0], iface[1], (lx, ly, lz))
                                         if is_comp and geom_comp == "岩石-岩石"
                                         else None),
                              head_blocks=((lx, ly, lz), head_len_in * u_sz)
                                          if is_comp and geom_comp == "压头-岩石"
                                          else None)
            st.pyplot(fig)
            close_fig(fig)
        with right:
            st.subheader("误差分布")
            fig = plot_err_hist(df, unit=disp_unit, factor=factor)
            st.pyplot(fig)
            close_fig(fig)
            st.subheader("汇总")
            s_show = s.copy()
            for rows, f in ((DIST_ROWS, factor), (TIME_ROWS, tfactor)):
                for k in rows:
                    if pd.notna(s_show.get(k)):
                        s_show[k] = s_show[k] * f
            labels = unit_labels(SUMMARY_LABELS, DIST_ROWS, disp_unit, "(m)")
            labels = unit_labels(labels, TIME_ROWS, time_unit, "(s)")
            st.dataframe(s_show.rename(labels).to_frame("值"))
        with st.expander("逐试验表格"):
            st.dataframe(display_table(df, disp_unit, factor,
                                       time_unit, tfactor))
        if place_label == "贝叶斯优化":
            bo_show = st.session_state.get("bo_result")
            if bo_show and bo_show.get("history"):
                with st.expander("贝叶斯优化记录"):
                    st.dataframe(_bo_history_frame(
                        bo_show["history"], disp_unit, factor))

    # ---------------------------------------------------------- tab 2: sweep
    with tab_sweep:
        st.subheader("单参数扫描（其余参数取侧栏当前值）")
        target = st.radio("扫描对象", ["定位器参数", "场景参数（噪声/鲁棒性）"])
        metric = st.selectbox("评估指标", list(METRIC_LABELS),
                              format_func=METRIC_LABELS.get)
        if target.startswith("定位器"):
            if is_rp:
                param_opts = ["v1", "v2", "grid_size",
                              "margin", "max_iter", "tol"]
                raw_defaults = {"v1": "3000, 5300, 5605, 7000",
                                "v2": "4000, 4800, 5605, 6500",
                                "v1": "3000, 4000, 5605, 7000",
                                "grid_size": "1, 2, 4, 8, 16",
                                "margin": "0.0, 0.05, 0.1, 0.2",
                                "max_iter": "5, 10, 20, 60, 150",
                                "tol": "0, 1e-7, 1e-6, 1e-5, 1e-4"}
            else:
                param_opts = ["grid_size", "margin", "velocity", "max_iter",
                              "tol"]
                raw_defaults = {"grid_size": "4, 8, 16, 24, 48",
                                "margin": "0.0, 0.05, 0.1, 0.2",
                                "velocity": "1500, 2600:8000:300, 10000",
                                "max_iter": "5, 10, 20, 60, 150",
                                "tol": "0, 1e-8, 1e-7, 1e-6, 1e-5"}
            param = st.selectbox("参数", param_opts,
                                 format_func=PARAM_LABELS.get)
            raw = st.text_input(
                "取值（逗号分隔，支持等间距 a:b:c 或（a,b,c））",
                raw_defaults[param])
            vals = parse_values(raw)   # 等间距 (a,b,c) = 从 a 到 b 含端点间隔 c，可与普通项混用
            if param in ("grid_size", "max_iter"):
                vals = [int(v) for v in vals]

            @st.cache_data(show_spinner="扫描运行中…（磁盘缓存）")
            def do_sweep(scenario_key, method, params, param, vals):
                sc = make_scenario(scenario_key)
                cls = (RefractionLocator if method.startswith("折射")
                       else GeigerLocator)
                return sweep(cls, {param: vals}, sc,
                             locator_kwargs=locator_kwargs(
                                 scenario_key, params, exclude=param,
                                 refr=method.startswith("折射")))
        else:
            param = st.selectbox("场景参数", ["sigma", "fs", "drop_p"],
                                 format_func=PARAM_LABELS.get)
            raw = st.text_input(
                "取值（逗号分隔，支持等间距 a:b:c 或（a,b,c））",
                                {"sigma": "0, 1e-6, 2e-6, 5e-6, 1e-5",
                                 "fs": "0, 2e6, 5e6, 1e7, 4e7",
                                 "drop_p": "0, 0.1, 0.2, 0.3"}[param])
            vals = parse_values(raw)   # 等间距 (a,b,c) = 从 a 到 b 含端点间隔 c，可与普通项混用

            @st.cache_data(show_spinner="扫描运行中…")
            def do_scenario_sweep(scenario_key, method, params, param, vals):
                sc = make_scenario(scenario_key)
                cls = (RefractionLocator if method.startswith("折射")
                       else GeigerLocator)
                loc = cls(sc.sensors,
                          **locator_kwargs(scenario_key, params,
                                           refr=method.startswith("折射")))
                frames = []
                for v in vals:
                    d = run_trials(loc, replace(sc, **{param: v}))
                    d[param] = v
                    frames.append(d)
                return pd.concat(frames, ignore_index=True)

        agg_map = {"err_p95": ("err", lambda x: x.quantile(0.95)),
                   "stderr_calibration": ("err", "median")}
        try:
            df2 = (do_sweep(SCENARIO_KEY, method_label, PARAMS, param, vals)
                   if target.startswith("定位器")
                   else do_scenario_sweep(SCENARIO_KEY, method_label, PARAMS,
                                          param, vals))
        except Exception as exc:
            st.error(f"扫描无法进行：{exc}")
            st.stop()
        src_col, agg = agg_map.get(metric, (metric, "median"))
        gcol = "err" if metric == "stderr_calibration" else src_col
        if metric == "stderr_calibration":
            df2 = df2.assign(_cal=df2["err"] / df2["stderr_pos"])
            gcol = "_cal"
        c1, c2 = st.columns(2)
        with c1:
            fig = plot_metric_vs_param(df2, param, metric=gcol, agg=agg,
                                       dist_unit=disp_unit,
                                       dist_factor=factor,
                                       time_unit=time_unit,
                                       time_factor=tfactor)
            st.pyplot(fig)
            close_fig(fig)
        with c2:
            fig = plot_metric_vs_param(df2, param, metric="runtime_ms")
            st.pyplot(fig)
            close_fig(fig)
        with st.expander("扫描结果表"):
            st.dataframe(display_table(df2, disp_unit, factor,
                                       time_unit, tfactor))
