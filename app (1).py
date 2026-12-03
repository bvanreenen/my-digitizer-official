"""NE111 Plot Digitizer - a Streamlit app for pulling x-y data out of a graph image.

How it works:
  1. Upload an image of a plot.
  2. Calibrate: click the origin, a point on the x-axis, and a point on the y-axis,
     and type in the real values at those spots.
  3. Digitize: click on the data points. Each dataset gets its own colour.
  4. Download everything as a CSV.
"""
import csv
import html
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

# Colours handed out to datasets, in order: bright but easy to tell apart.
COLORS = ["#ef4444", "#10b981", "#3b82f6", "#f59e0b",
          "#a855f7", "#06b6d4", "#ec4899", "#84cc16"]
CAL_COLOR = "#7c3aed"
CAL_STEPS = ["the origin", "a point on the x-axis", "a point on the y-axis"]
CAL_TAGS = ["O", "X", "Y"]

# ---------------------------------------------------------------------------
# Look and feel: custom CSS injected into the page
# ---------------------------------------------------------------------------
CSS = """
<style>
/* Soft lavender page and a pastel gradient sidebar */
.stApp { background: linear-gradient(180deg, #fdfbff 0%, #f3eefe 100%); }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ede4ff 0%, #fce7f3 55%, #e0f2fe 100%);
}
section[data-testid="stSidebar"] h2 {
    color: #5b21b6; font-size: 1.1rem; margin-top: .6rem;
    border-bottom: 2px solid rgba(124, 58, 237, .25); padding-bottom: .3rem;
}

/* Gradient header banner */
.hero {
    background: linear-gradient(120deg, #7c3aed 0%, #db2777 55%, #f59e0b 100%);
    color: white; padding: 1.3rem 1.8rem; border-radius: 20px;
    box-shadow: 0 10px 28px rgba(124, 58, 237, .28); margin-bottom: 1.2rem;
}
.hero h1 { color: white; margin: 0; padding: 0; font-size: 2.2rem; }
.hero p { margin: .25rem 0 0; opacity: .92; font-size: 1.02rem; }
.steps { display: flex; gap: .5rem; margin-top: .9rem; flex-wrap: wrap; }
.step {
    background: rgba(255, 255, 255, .18); padding: .25rem .8rem;
    border-radius: 999px; font-size: .85rem;
}
.step.done { background: white; color: #7c3aed; font-weight: 700; }
.step.now { background: rgba(255, 255, 255, .38); font-weight: 700;
            outline: 2px solid white; }

/* White rounded cards (containers with border=True) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white; border-radius: 18px !important;
    border: 1px solid #ece4ff !important;
    box-shadow: 0 6px 20px rgba(31, 21, 53, .07);
}

/* Coloured tags for datasets */
.chip {
    display: inline-block; padding: .22rem .75rem; margin: .15rem .3rem .15rem 0;
    border-radius: 999px; color: white; font-size: .85rem; font-weight: 600;
}
.chip.active { box-shadow: 0 0 0 3px rgba(124, 58, 237, .35); }

/* Rounded buttons, gradient download button, rounded image */
.stButton > button { border-radius: 12px; font-weight: 600; }
.stDownloadButton > button {
    background: linear-gradient(120deg, #7c3aed, #db2777) !important;
    color: white !important; border: none !important;
    border-radius: 12px; font-weight: 700;
}
iframe { border-radius: 14px; box-shadow: 0 6px 20px rgba(31, 21, 53, .12); }
</style>
"""


def hero_html(stage):
    """Header banner with a progress tracker. stage = index of the current step."""
    names = ["🖼️ Upload", "📐 Calibrate", "🎯 Digitize", "📥 Export"]
    pills = "".join(
        f'<span class="step {"done" if i < stage else "now" if i == stage else ""}">'
        f'{"✓ " if i < stage else ""}{name}</span>'
        for i, name in enumerate(names))
    return (f'<div class="hero"><h1>📈 Plot Digitizer</h1>'
            f'<p>Turn a picture of a graph back into numbers.</p>'
            f'<div class="steps">{pills}</div></div>')


def chips_html(datasets, active):
    """One coloured tag per dataset, showing its name and number of points."""
    return "".join(
        f'<span class="chip{" active" if i == active else ""}" '
        f'style="background:{d["color"]}">{html.escape(d["name"])} · {len(d["points"])}</span>'
        for i, d in enumerate(datasets))


# ---------------------------------------------------------------------------
# Pure helper functions (no Streamlit in here, so they are easy to test)
# ---------------------------------------------------------------------------

def load_image(file):
    """Open any png/jpg/gif/tiff (colour or greyscale) as an RGB image."""
    img = Image.open(file)
    img.seek(0)  # animated GIFs / multi-page TIFFs: use the first frame
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        # 16-bit or float greyscale (common in scanned TIFFs): stretch to 0-255
        a = np.asarray(img, dtype=float)
        span = a.max() - a.min()
        a = (a - a.min()) / (span if span else 1) * 255
        img = Image.fromarray(a.astype(np.uint8))
    return img.convert("RGB")


def to_axis(value, log):
    """Real value -> the space where the axis is linear (log10 for log axes)."""
    return np.log10(value) if log else value


def from_axis(value, log):
    """Inverse of to_axis."""
    return 10 ** value if log else value


def fit_calibration(cal_px, x0, y0, x1, y1, xlog, ylog):
    """Build the pixel -> data map from three clicked calibration points.

    cal_px = [origin, x-axis point, y-axis point] in pixel coordinates.
    The origin has value (x0, y0), the x-axis point (x1, y0), the y-axis
    point (x0, y1).

    Returns a 2x3 matrix M with [X, Y] = M @ [px, py, 1], where X and Y are in
    axis space (log10 of the value on a log axis). Because it is a general
    affine map, it automatically handles scans that are rotated or skewed.
    """
    P = np.array([[px, py, 1.0] for px, py in cal_px])
    X = np.array([to_axis(x0, xlog), to_axis(x1, xlog), to_axis(x0, xlog)])
    Y = np.array([to_axis(y0, ylog), to_axis(y0, ylog), to_axis(y1, ylog)])
    return np.vstack([np.linalg.solve(P, X), np.linalg.solve(P, Y)])


def pixel_to_data(M, px, py, xlog, ylog):
    X, Y = M @ np.array([px, py, 1.0])
    return float(from_axis(X, xlog)), float(from_axis(Y, ylog))


def data_to_pixel(M, x, y, xlog, ylog):
    """Inverse map, used when the user edits values in the table."""
    target = np.array([to_axis(x, xlog), to_axis(y, ylog)]) - M[:, 2]
    px, py = np.linalg.solve(M[:, :2], target)
    return float(px), float(py)


def build_csv(datasets, xlabel, ylabel, convert):
    """CSV in the handout's layout: names row, labels row, then x/y pairs."""
    values = [[convert(px, py) for px, py in ds["points"]] for ds in datasets]
    n_rows = max((len(v) for v in values), default=0)

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([cell for ds in datasets for cell in (ds["name"], "")])
    writer.writerow([xlabel, ylabel] * len(datasets))
    for i in range(n_rows):
        row = []
        for v in values:
            row += [f"{v[i][0]:.6g}", f"{v[i][1]:.6g}"] if i < len(v) else ["", ""]
        writer.writerow(row)
    return out.getvalue()


def view_box(width, height, zoom, cx, cy):
    """The part of the image to show: 1/zoom of each side, centred at (cx, cy)
    given as fractions of the width and height, kept inside the image."""
    vw, vh = width / zoom, height / zoom
    left = min(max(cx * width - vw / 2, 0), width - vw)
    top = min(max(cy * height - vh / 2, 0), height - vh)
    return left, top, vw, vh


def render_view(img, box, display_width, cal_px, datasets):
    """Crop/zoom the image and draw the calibration marks and data points."""
    left, top, vw, vh = box
    scale = display_width / vw
    size = (display_width, max(1, round(vh * scale)))
    view = img.resize(size, Image.Resampling.BICUBIC,
                      box=(left, top, left + vw, top + vh))
    draw = ImageDraw.Draw(view)
    r = 6

    def to_view(px, py):
        return (px - left) * scale, (py - top) * scale

    # Calibration points: purple crosshair with a white halo and a labelled badge
    for tag, (px, py) in zip(CAL_TAGS, cal_px):
        x, y = to_view(px, py)
        for colour, w in (("white", 6), (CAL_COLOR, 3)):
            draw.line([(x - 3 * r, y), (x + 3 * r, y)], fill=colour, width=w)
            draw.line([(x, y - 3 * r), (x, y + 3 * r)], fill=colour, width=w)
        bx, by = x + 2 * r, y + 2 * r
        draw.rounded_rectangle([bx, by, bx + 16, by + 16], radius=5,
                               fill=CAL_COLOR, outline="white", width=2)
        draw.text((bx + 5, by + 2), tag, fill="white")

    # Data points: bright dots in the dataset's colour with a white ring
    for ds in datasets:
        for px, py in ds["points"]:
            x, y = to_view(px, py)
            draw.ellipse([x - r, y - r, x + r, y + r],
                         fill=ds["color"], outline="white", width=2)
    return view, scale


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------

def new_dataset():
    """Make a dataset with the next free name and an unused colour."""
    s = st.session_state
    s.dataset_counter += 1
    used = {ds["color"] for ds in s.datasets}
    color = next((c for c in COLORS if c not in used),
                 COLORS[s.dataset_counter % len(COLORS)])
    return {"id": s.dataset_counter, "name": f"Dataset {s.dataset_counter}",
            "color": color, "points": []}


def reset_state():
    s = st.session_state
    s.cal_px = []
    s.datasets = []
    s.dataset_counter = 0
    s.datasets.append(new_dataset())
    s.active = 0
    s.last_click = None
    s.table_version = 0


def points_changed():
    """Call whenever points change, so the editable table refreshes."""
    st.session_state.table_version += 1


def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    s = st.session_state
    if "datasets" not in s:
        reset_state()

    # Placeholder for the header; it's filled in once we know the progress.
    hero = st.empty()

    # ---------------- Sidebar: upload, axes, datasets, view -----------------
    with st.sidebar:
        st.header("🖼️ 1. Image")
        file = st.file_uploader("Upload a plot",
                                type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])

        st.header("📐 2. Axes")
        c1, c2 = st.columns(2)
        xlabel = c1.text_input("x-axis label", "x")
        ylabel = c2.text_input("y-axis label", "y")
        xlog = c1.radio("x scale", ["Linear", "Log"], horizontal=True) == "Log"
        ylog = c2.radio("y scale", ["Linear", "Log"], horizontal=True) == "Log"

        st.caption("Real values at the three calibration points")
        x0 = c1.number_input("x at origin", value=1.0 if xlog else 0.0, format="%g")
        y0 = c2.number_input("y at origin", value=1.0 if ylog else 0.0, format="%g")
        x1 = c1.number_input("x at x-axis point", value=10.0 if xlog else 1.0, format="%g")
        y1 = c2.number_input("y at y-axis point", value=10.0 if ylog else 1.0, format="%g")

        if st.button("🔄 Redo calibration", use_container_width=True):
            s.cal_px = []
            points_changed()
            st.rerun()

    if file is None:
        hero.markdown(hero_html(0), unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("#### 👋 Welcome! Upload a picture of a graph in the sidebar to begin.")
            c1, c2, c3 = st.columns(3)
            c1.markdown("**📐 Calibrate**  \nClick the origin, a point on the x-axis "
                        "and a point on the y-axis, then type their values.")
            c2.markdown("**🎯 Digitize**  \nClick along each line. Every dataset "
                        "gets its own colour.")
            c3.markdown("**📥 Export**  \nCheck or edit the values in the table, "
                        "then download them as a CSV.")
        return

    # New image uploaded: start fresh.
    image_id = (file.name, file.size)
    if s.get("image_id") != image_id:
        reset_state()
        s.image_id = image_id
    img = load_image(file)

    # ---------------- Calibration ----------------
    M, cal_error = None, None
    if len(s.cal_px) == 3:
        if (xlog and min(x0, x1) <= 0) or (ylog and min(y0, y1) <= 0):
            cal_error = "Log axes need calibration values greater than 0."
        elif x0 == x1 or y0 == y1:
            cal_error = "The two x values (and the two y values) must be different."
        else:
            try:
                M = fit_calibration(s.cal_px, x0, y0, x1, y1, xlog, ylog)
            except np.linalg.LinAlgError:
                cal_error = "Calibration points are in a line. Click 'Redo calibration'."

    def convert(px, py):
        return pixel_to_data(M, px, py, xlog, ylog)

    # ---------------- Sidebar: datasets and view ----------------
    with st.sidebar:
        st.header("🎨 3. Datasets")
        names = [ds["name"] for ds in s.datasets]
        s.active = min(s.active, len(s.datasets) - 1)
        s.active = st.selectbox("Active dataset", range(len(names)),
                                index=s.active, format_func=lambda i: names[i])
        ds = s.datasets[s.active]
        ds["name"] = st.text_input("Dataset name", ds["name"], key=f"name_{ds['id']}")

        b1, b2, b3 = st.columns(3)
        if b1.button("➕ New", use_container_width=True):
            s.datasets.append(new_dataset())
            s.active = len(s.datasets) - 1
            points_changed()
            st.rerun()
        if b2.button("↩️ Undo", use_container_width=True, disabled=not ds["points"]):
            ds["points"].pop()
            points_changed()
            st.rerun()
        if b3.button("🗑️ Delete", use_container_width=True):
            s.datasets.pop(s.active)
            if not s.datasets:
                s.datasets.append(new_dataset())
            s.active = max(0, s.active - 1)
            points_changed()
            st.rerun()

        st.header("🔍 4. View")
        display_width = st.slider("Display width (px)", 400, 1400, 800, 50)
        zoom = st.select_slider("Zoom", [1, 1.5, 2, 3, 4, 6, 8], value=1)
        cx, cy = 0.5, 0.5
        if zoom > 1:
            cx = st.slider("Pan left / right", 0.0, 1.0, 0.5, 0.01)
            cy = st.slider("Pan up / down", 0.0, 1.0, 0.5, 0.01)

    # ---------------- Header progress tracker ----------------
    if M is None:
        stage = 1
    elif not any(d["points"] for d in s.datasets):
        stage = 2
    else:
        stage = 3
    hero.markdown(hero_html(stage), unsafe_allow_html=True)

    # ---------------- Main area: image + table ----------------
    left_col, right_col = st.columns([3, 2])

    with left_col, st.container(border=True):
        if len(s.cal_px) < 3:
            st.info(f"**Calibration {len(s.cal_px) + 1}/3:** "
                    f"click {CAL_STEPS[len(s.cal_px)]}.", icon="📐")
        elif cal_error:
            st.error(cal_error)
        else:
            st.success(f"Calibrated! Click points for **{ds['name']}**.", icon="🎯")

        box = view_box(img.width, img.height, zoom, cx, cy)
        view, scale = render_view(img, box, display_width, s.cal_px, s.datasets)
        click = streamlit_image_coordinates(view, key="plot")

        # The component keeps returning the last click on every rerun,
        # so only act on clicks we haven't handled yet.
        if click is not None:
            click_id = click.get("unix_time", (click["x"], click["y"]))
            if click_id != s.last_click:
                s.last_click = click_id
                vx = click["x"] * view.width / click.get("width", view.width)
                vy = click["y"] * view.height / click.get("height", view.height)
                point = (box[0] + vx / scale, box[1] + vy / scale)
                if len(s.cal_px) < 3:
                    s.cal_px.append(point)
                else:
                    ds["points"].append(point)
                points_changed()
                st.rerun()

    with right_col, st.container(border=True):
        st.markdown(chips_html(s.datasets, s.active), unsafe_allow_html=True)
        st.subheader(f"📋 {ds['name']}")
        if M is None:
            st.caption("Finish calibrating to see values here.")
        else:
            df = pd.DataFrame([convert(px, py) for px, py in ds["points"]],
                              columns=["x", "y"], dtype=float)
            edited = st.data_editor(
                df, num_rows="dynamic", use_container_width=True,
                key=f"table_{ds['id']}_{s.table_version}",
                column_config={"x": st.column_config.NumberColumn(xlabel, format="%.6g"),
                               "y": st.column_config.NumberColumn(ylabel, format="%.6g")})

            # Edits in the table move the dots on the image.
            new = edited.dropna().astype(float)
            if len(new) != len(df) or not np.allclose(new.values, df.values):
                if (xlog and (new["x"] <= 0).any()) or (ylog and (new["y"] <= 0).any()):
                    st.error("Values on a log axis must be greater than 0.")
                else:
                    ds["points"] = [data_to_pixel(M, x, y, xlog, ylog)
                                    for x, y in new.itertuples(index=False)]
                    points_changed()
                    st.rerun()

            st.download_button(
                "📥 Download CSV (all datasets)",
                build_csv(s.datasets, xlabel, ylabel, convert),
                file_name="digitized_data.csv", mime="text/csv",
                use_container_width=True, type="primary")


if __name__ == "__main__":
    main()
