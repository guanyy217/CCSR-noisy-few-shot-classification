"""Recompute CCSR paper figures from local measurements and optional user-supplied photos."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import io
import math
import os
import statistics as stat
import tempfile

DATA = Path(__file__).resolve().parent / "data"
SHOTS = (4, 8, 16)
GAMMAS = (0.5, 2, 8, 32)
BETAS = (0.25, 1, 4)
SOURCES = ("raw", "ccsr", "Cleaner", "SimNL", "CRoF-s")
NAMES = ("ProKeR", "CCSR", "CLIPCleaner", "SimNL", "CRoF-s")
META = {"CreationDate": None, "ModDate": None}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def task(row):
    return (row["dataset"], int(row["seed"]), row["noise"], float(row["rate"]), int(row["shot"]))


def parameter_statistics(out):
    # A cell contains 24 independent grouping keys, each with five support draws.
    draws = defaultdict(lambda: defaultdict(dict))
    codes = {}
    for row in read_csv("development.csv"):
        config = tuple(float(row[k]) for k in ("lam", "tau", "gamma", "beta"))
        code = row["method"]
        require(codes.setdefault(config, code) == code, "Inconsistent method identifier")
        dataset, seed, noise, rate, shot = task(row)
        acc = float(row["acc"])
        group = draws[config][dataset, noise, rate, shot]
        require(seed not in group and 0 <= acc <= 100, "Duplicate or invalid accuracy")
        group[seed] = acc

    expected = set(product(range(0, 11, 2), (.5, .75, 1, 1.25, 1.5, 2), GAMMAS, BETAS))
    conditions = set(product(("AID", "UCM"), ("flip_random", "flip_confusion"), (.2, .4), SHOTS))
    require(set(draws) == expected and len(set(codes.values())) == 432, "Incomplete parameter grid")
    full, by_condition = {}, []
    for config, groups in sorted(draws.items()):
        require(set(groups) == conditions, "Missing development condition")
        means, sds = [], []
        for key, obs in sorted(groups.items()):
            require(set(obs) == {101, 202, 303, 404, 505}, "Expected five draws per condition")
            means.append(stat.fmean(obs.values()))
            sds.append(stat.stdev(obs.values()))  # sample SD, divisor n-1
            if config[:2] == (10, .5):
                by_condition.append((codes[config], *config, *key, len(obs), means[-1], sds[-1]))
        full[config] = (stat.fmean(means), stat.fmean(sds))
    selected = max(full, key=lambda cfg: full[cfg][0])
    require(selected == (10, .5, 32, 4), "Development optimum does not match the paper")
    subset = {cfg[2:]: values for cfg, values in full.items() if cfg[:2] == selected[:2]}
    prefix = ["method", "lam", "tau", "gamma", "beta"]
    write_csv(out / "conditions.csv", prefix + ["dataset", "noise", "rate", "shot", "n", "mean", "sd"],
              by_condition)
    for name, configs in [("search", full), ("grid", [cfg for cfg in full if cfg[:2] == selected[:2]])]:
        write_csv(out / (name + ".csv"), prefix + ["size", "mean", "sd", "selected"],
                  ((codes[cfg], *cfg, sum(len(g) for g in draws[cfg].values()), *full[cfg], int(cfg == selected))
                   for cfg in configs))
    print("Fig. 2:", len(full), "settings,", len(subset), "cells per panel. Selected", codes[selected])
    return subset, selected[2:]


def runtime_statistics(out):
    # All five columns must refer to the same support draw and flip condition.
    rows, excluded, seen = [], [], set()
    by_shot = defaultdict(list)
    for row in read_csv("timings.csv"):
        key = task(row)
        require(key not in seen and row["missing"] in ("0", "1"), "Bad timing key")
        seen.add(key)
        if row["missing"] == "1":
            excluded.append(key)
            continue
        ms = [float(row[k]) * (1000 if k in ("Cleaner", "SimNL", "CRoF-s") else 1) for k in SOURCES]
        require(all(math.isfinite(t) and t > 0 for t in ms), "Bad timing observation")
        rows.append((*key, *ms))
        by_shot[key[-1]].append(ms)
    require(len(seen) == 720 and len(excluded) == 24, "Mismatched timing subset")
    require([len(by_shot[s]) for s in SHOTS] == [216, 240, 240], "Wrong sample sizes")
    keys = ["dataset", "seed", "noise", "rate", "shot"]
    write_csv(out / "excluded.csv", keys, excluded)
    write_csv(out / "matched-ms.csv", keys + list(SOURCES), rows)
    medians = {s: [stat.median(col) for col in zip(*by_shot[s])] for s in SHOTS}
    write_csv(out / "medians-matched.csv", ["shot", *SOURCES],
              ((s, *medians[s]) for s in SHOTS))
    print("Fig. 3:", len(rows), "matched tasks,", len(excluded), "excluded.")
    return medians


def photo_inputs(args, specs):
    """Only decode the two source images. Never render or import a supplied PDF page."""
    from PIL import Image
    import pymupdf as pdf

    found = {}
    wanted = {s["rgb_sha256"] for s in specs}
    if args.photo_pdf:
        with pdf.open(args.photo_pdf) as src:
            for page in src:
                for xref, _, width, height, *_ in page.get_images():
                    if (width, height) != (256, 256):
                        continue
                    blob = src.extract_image(xref)["image"]
                    with Image.open(io.BytesIO(blob)) as im:
                        pixels = im.convert("RGB").tobytes()
                    digest = sha256(pixels).hexdigest()
                    if digest in wanted:
                        found[digest] = pixels
    elif args.photos:
        for spec in specs:
            target = spec["rgb_sha256"]
            for path in args.photos.rglob(spec["filename"]):
                with Image.open(path) as im:
                    require(im.size == (256, 256), f"Bad dimensions: {path.name}")
                    pixels = im.convert("RGB").tobytes()
                if sha256(pixels).hexdigest() == target:
                    found[target] = pixels
                    break
    else:
        return None
    require(set(found) == wanted, "Original photo missing or RGB hash differs. Check the files in examples.csv.")
    photos = []
    for spec in specs:
        digest = spec["rgb_sha256"]
        buf = io.BytesIO()
        Image.frombytes("RGB", (256, 256), found[digest]).save(buf, format="PNG")
        photos.append(buf.getvalue())
        print("Fig. 1: verified RGB", spec["filename"], digest)
    return photos


def preview(path):
    import pymupdf as pdf
    with pdf.open(path) as doc:
        doc[0].get_pixmap(dpi=300).save(path.with_suffix(".png"))


def schematic(fig, spec, area):
    """Normalized editable geometry, not an aerial photo or a segmentation."""
    from matplotlib.patches import Rectangle, Circle
    left, top, right, bottom = area
    ax = fig.add_axes([left/250, 1-bottom/135, (right-left)/250, (bottom-top)/135])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    def rect(x, y, w, h, face, edge="none", lw=1):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw))
    def line(x, y, color="white", lw=.95):
        ax.plot(x, y, color=color, linewidth=lw, solid_capstyle="butt")
    if spec["scene"] == "swimming pool":
        rect(0, 0, 1, 1, "wheat")
        rect(.16, .07, .68, .86, "deepskyblue", "white", 2)
        for x in [.33, .50, .67]:
            line([x, x], [.07, .93], "midnightblue", .75)
        for x in [.245, .415, .585, .755]:
            for y in [.13, .87]:
                line([x-.035, x+.035], [y, y], "navy")
        for y in [.24, .74]:
            ax.add_patch(Circle((.08, y), .04, facecolor="white", edgecolor="firebrick", linewidth=1.5))
    else:
        rect(0, 0, 1, 1, "seagreen")
        rect(.21, .06, .58, .88, "steelblue", "white")
        rect(.28, .06, .44, .88, "none", "white")
        rect(.28, .25, .44, .50, "none", "white")
        line([.5, .5], [.25, .75])
        line([.155, .845], [.5, .5], "black", 1.45)


def pipeline(out, specs, photos, font):
    import pymupdf as pdf
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    width, height = 250, 135
    fig = plt.figure(figsize=(width/72, height/72))
    def label(x, y, text, size, color="black"):
        prop = FontProperties(family=font, weight="bold", size=size)
        fig.text(x/width, 1-y/height, text, ha="center", va="center", fontproperties=prop, color=color)
    label(125, 8, "Both images are labeled as tennis courts", 11.8)
    areas = []
    for spec in specs:
        x, top, side = (float(spec[k]) for k in ("center_x_pt", "top_pt", "side_pt"))
        label(x, 127, spec["caption"], 9.4, spec["color"])
        areas.append((x-side/2, top, x+side/2, top+side))
        if photos is None:
            schematic(fig, spec, areas[-1])
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", metadata=META)
    plt.close(fig)
    target = out / ("pipeline.pdf" if photos else "pipeline-schematic.pdf")
    with pdf.open(stream=buf.getvalue(), filetype="pdf") as doc:
        if photos:
            for photo, area in zip(photos, areas):
                doc[0].insert_image(pdf.Rect(area), stream=photo)
        doc.save(target, garbage=4, deflate=True, no_new_id=True)
    with pdf.open(target) as doc:
        tiles = sorted(doc[0].get_image_info(xrefs=True), key=lambda item: item["bbox"][0])
        require(len(tiles) == (2 if photos else 0), "Unexpected image object count")
        for spec, area, image in zip(specs, areas, tiles):
            require(tuple(image["bbox"]) == area, "Unexpected placement")
            require(sha256(pdf.Pixmap(doc, image["xref"]).samples).hexdigest() == spec["rgb_sha256"],
                    "Saved image changed")
    preview(target)
    print("Fig. 1:", target.name, "(original photos)" if photos else "(vector illustration only)")


def parameters(out, grid, selected):
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(250/72, 115/72), dpi=150)
    a = fig.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 250), ylim=(115, 0))
    a.axis("off")
    def text(x, y, s, size, bold=False, color="#161616", align="center"):
        a.text(x, y, s, fontsize=size, ha=align, va="center", color=color,
               weight="bold" if bold else "normal")
    def box(x, y, w, h, fill, edge, lw, z=1):
        a.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    for j, (name, cmap) in enumerate([("(a) Balanced accuracy (%)", "Blues"),
                                      ("(b) Mean SD (points)", "Oranges")]):
        left = 2 + j * 126
        text(left+58.5, 6, name, 8.7, True)
        values = np.array([[grid[g, b][j] for b in BETAS] for g in GAMMAS])
        scaled = (values-values.min()) / np.ptp(values)
        text(left+10, 22, r"$\gamma\,\backslash\,\beta$", 9.3)
        for col, beta in enumerate(BETAS):
            text(left+38+col*33, 22, f"{beta:g}", 8.6, True)
        for row, gamma in enumerate(GAMMAS):
            y = 29 + row*20.6
            text(left+17, y+10.25, f"{gamma:g}", 8.6, True, align="right")
            for col, beta in enumerate(BETAS):
                x = left+21.5+col*33
                color = mpl.colormaps[cmap](.06 + .71*scaled[row, col])
                box(x, y, 33, 20.6, color, "white", .8)
                brightness = sum(v*w for v, w in zip(color[:3], [.2126, .7152, .0722]))
                chosen = (gamma, beta) == selected
                text(x+16.5, y+10.3, f"{values[row, col]:.2f}", 8.8, chosen,
                     "white" if brightness < .49 else "black")
                if chosen:
                    box(x+.45, y+.45, 32.1, 19.7, "none", "black", 1.05, 2)
                    box(x+1.2, y+1.2, 30.6, 18.2, "none", "white", .48, 2)
    a.plot([125, 125], [1, 112], color="#bdbdbd", lw=.45, solid_capstyle="butt", zorder=2)
    name = out / "parameters.pdf"
    fig.savefig(name, facecolor="white", metadata=META)
    plt.close(fig)
    preview(name)


def runtime(out, medians):
    import numpy as np
    import matplotlib.pyplot as plt
    palette = ["xkcd:cobalt blue", "xkcd:golden yellow", "xkcd:emerald green"]
    fig = plt.figure(figsize=(250/72, 188/72))
    ax = fig.add_axes([.22, .165, .768, .742])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d4d9df", linewidth=.48)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_yticks(np.arange(5), NAMES)
    ax.set_ylim(4.49, -.49)
    ax.set_xticks([0, 400, 800, 1200, 1600])
    ax.set_xlim(0, 1860)
    ax.tick_params(length=2, labelsize=8.7, pad=2)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.get_yticklabels()[1].set_weight("bold")
    ax.set_xlabel("Median CPU time per task (ms)", fontsize=9.25, labelpad=2)
    for j, (color, hatch, k) in enumerate(zip(palette, ["", "//", chr(92)*2], SHOTS)):
        values = medians[k]
        y = np.arange(5) + (j-1)*.268
        bars = ax.barh(y, values, height=.24, color=color, hatch=hatch, edgecolor="black",
                       linewidth=.48, label=str(k))
        require(np.allclose([b.get_width() for b in bars], values), "Bar width mismatch")
        for x, pos in zip(values, y):
            ax.text(x+25, pos, f"{x:.1f}", fontsize=7.9, va="center", ha="left")
    fig.text(.018, .955, "Images per class", va="center", fontsize=9.2, fontweight="bold")
    fig.legend(ncol=3, loc="center", bbox_to_anchor=(.659, .955), fontsize=9, frameon=False,
               handlelength=1.8, columnspacing=1.45, handletextpad=.45)
    name = out / "runtime.pdf"
    fig.savefig(name, metadata=META)
    plt.close(fig)
    preview(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Destination for new figures and statistics")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--photos", type=Path, help="Directory containing the two original PatternNet JPEGs")
    inputs.add_argument("--photo-pdf", type=Path, help="Original pipeline.pdf containing the two raw photos")
    parser.add_argument("--font", choices=("auto", "stix", "times"), default="auto")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.photo_pdf and args.photo_pdf.resolve() == out / "pipeline.pdf":
        parser.error("Please use a separate output directory to protect your input PDF.")
    # Keep the font cache and transient files inside the selected output directory.
    with tempfile.TemporaryDirectory(dir=out) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["XDG_CACHE_HOME"] = cache
        tempfile.tempdir = cache
        import matplotlib as mpl
        from matplotlib import font_manager
        has_times = any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist)
        if args.font == "times" and not has_times:
            parser.error("Times New Roman not found. Use --font stix or --font auto.")
        font = "Times New Roman" if has_times and args.font != "stix" else "STIXGeneral"
        print("Font:", font)
        mpl.rcdefaults()
        mpl.rcParams.update({"font.family": font, "font.size": 8.5, "mathtext.fontset": "stix",
                             "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})
        specs = list(read_csv("examples.csv"))
        photos = photo_inputs(args, specs)
        pipeline(out, specs, photos, font)
        grid, selected = parameter_statistics(out)
        parameters(out, grid, selected)
        mpl.rcParams.update({"font.size": 9.25, "hatch.linewidth": .45, "axes.linewidth": .65,
                             "figure.facecolor": "white", "axes.unicode_minus": False})
        runtime(out, runtime_statistics(out))


if __name__ == "__main__":
    main()
