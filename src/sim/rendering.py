"""Render recorded MuJoCo states with synchronized torque and contact traces.
"""

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.sim.simulation import Episode

MODES = {
    "external": "EXTERNAL ASSISTANCE",
    "none": "NO ASSISTANCE",
    "gc": "GRAVITY COMPENSATION",
    "pd": "PD ASSISTANCE",
}
VIDEO_COLORS = {"external": "#ac7bcb", "none": "#9fc9db", "gc": "#64d9ba", "pd": "#ffad70"}
PASS, FAIL = "#64d9ba", "#ff827b"
HEADER_PX, FOOTER_PX = 88, 156  # text bands above and below the rendered scene


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """DejaVu Sans where installed, otherwise Pillow's bundled font."""
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _overlay(frame: np.ndarray, episode: Episode, index: int, title: str) -> Image.Image:
    """Show the full-run outcome separately from quantities observed up to the displayed sample."""
    scene = Image.fromarray(frame)
    canvas = Image.new("RGB", (scene.width, scene.height + HEADER_PX + FOOTER_PX), "#0c1723")
    canvas.paste(scene, (0, HEADER_PX))
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    a, mode = episode.arrays, episode.config.exo
    time_s = a["time_s"][index]
    duration_s = episode.config.duration_s
    recovered = episode.metrics["recovered"]
    outcome = "RECOVERED" if recovered else "FAILED"
    color = PASS if recovered else FAIL
    draw.text((20, 12), title, font=_font(21), fill=VIDEO_COLORS[mode])
    draw.text(
        (20, 44),
        f"{episode.config.profile}   {time_s:.3f} s",
        font=_font(17),
        fill="#d7e2ec",
    )
    draw.text(
        (width - 20, 44), f"{duration_s:g} s outcome   {outcome}", anchor="ra", font=_font(17), fill=color
    )
    draw.rectangle((0, 82, width, 87), fill="#26394c")
    draw.rectangle((0, 82, round(width * time_s / duration_s), 87), fill=VIDEO_COLORS[mode])
    y = height - FOOTER_PX
    human = a["human_torque_nm"][index]
    exo = a["exo_applied_nm"][index].sum()
    draw.text((20, y + 10), f"Human ankle {human:+6.1f} Nm", font=_font(18), fill="#9fc9db")
    draw.text((20, y + 38), f"Device ankle {exo:+6.1f} Nm", font=_font(18), fill="#ffad70")
    draw.text(
        (20, y + 67),
        f"Lean {np.degrees(a['lean_rad'][index]):+5.1f} deg | speed {a['velocity_rad_s'][index]:+.3f} rad/s",
        font=_font(15),
        fill="white",
    )
    # A 30 Hz video can skip the violating step. Keep the scorer's time visible after it passes.
    first = episode.metrics["first_contact_violation_s"]
    violated = first is not None and first <= time_s
    label = f"FIRST CONTACT VIOLATION   {first:.3f} s" if violated else "CONTACT VALID SO FAR"
    draw.text((20, y + 95), label, font=_font(16), fill=FAIL if violated else PASS)
    source = "Required reactions" if episode.config.model == "paper" else "Measured floor contact"
    margin_mm = 1000 * a["cop_margin_m"][index]
    margin = f"{margin_mm:+.2f} mm" if np.isfinite(margin_mm) else "unavailable"
    draw.text((20, y + 121), f"{source}   |   CoP margin {margin}", font=_font(14), fill="#b2bdcb")
    if a["push_n"][index] != 0:
        draw.text((20, 102), f"PUSH {a['push_n'][index]:+.0f} N", font=_font(22), fill="#ffad70")
    return canvas


def comparison_video(
    episodes: list[Episode],
    output: str | Path,
    fps: int = 30,
    width: int = 480,
    height: int = 640,
    titles: list[str] | None = None,
) -> Path:
    """Render synchronized panels, an MP4, a poster and a compact animated preview."""
    if not episodes or fps <= 0:
        raise ValueError("At least one episode and positive fps are required")
    if titles is None:
        titles = [MODES[episode.config.exo] for episode in episodes]
    if len(titles) != len(episodes):
        raise ValueError("Provide one title per episode")
    durations = [episode.config.duration_s for episode in episodes]
    if not np.allclose(durations, durations[0]):
        raise ValueError("Paired videos require matching episode durations")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    scene_height = height - HEADER_PX - FOOTER_PX
    preview_stride = max(1, round(fps / 8))  # the GIF keeps about 8 frames per second
    scenes, previews, preview_times = [], [], []
    try:
        for episode in episodes:
            model = mujoco.MjModel.from_xml_string(episode.xml)
            renderer = mujoco.Renderer(model, height=scene_height, width=width)
            scenes.append((model, mujoco.MjData(model), renderer))
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation = 125, -10
        camera.distance = 3.1
        camera.lookat[:] = [0.05, 0, 0.85]
        frame_count = max(1, round(durations[0] * fps))
        violations = [episode.metrics["first_contact_violation_s"] for episode in episodes]
        # The poster shows the first frame at or after any arm's violation, else the opening frame.
        first = min((time for time in violations if time is not None), default=0.0)
        poster_frame = min(frame_count - 1, int(np.ceil(first * fps)))
        writer = imageio.get_writer(output, fps=fps, codec="libx264", quality=8, macro_block_size=1)
        with writer:
            for frame_i in range(frame_count):
                # Show any violation after the last regular video sample, even in a sub-frame run.
                time_s = durations[0] if frame_i == frame_count - 1 else frame_i / fps
                panels = []
                for episode, title, (model, data, renderer) in zip(episodes, titles, scenes, strict=True):
                    a = episode.arrays
                    index = min(np.searchsorted(a["time_s"], time_s), len(a["time_s"]) - 1)
                    data.qpos[:], data.qvel[:] = a["qpos"][index], a["qvel"][index]
                    data.ctrl[:] = np.r_[a["human_applied_nm"][index], a["exo_applied_nm"][index]]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera)
                    panels.append(np.asarray(_overlay(renderer.render(), episode, index, title)))
                combined = np.concatenate(panels, axis=1)
                writer.append_data(combined)
                if frame_i == poster_frame:
                    Image.fromarray(combined).save(output.with_name(output.stem + "_poster.png"))
                if frame_i % preview_stride == 0 or frame_i == frame_count - 1:
                    preview_times.append(round(100 * frame_i / fps))
                    preview = Image.fromarray(combined)
                    preview.thumbnail((960, 480))
                    previews.append(preview.copy())
        # GIF durations are quantized to 10 ms. Round timestamps to avoid drift.
        preview_times.append(round(100 * frame_count / fps))
        previews[0].save(
            output.with_suffix(".gif"),
            save_all=True,
            append_images=previews[1:],
            duration=(10 * np.diff(preview_times)).tolist(),
            loop=0,
        )
    finally:
        for _, _, renderer in scenes:
            renderer.close()
    return output


def plot_comparison(episodes: list[Episode], output: str | Path) -> None:
    """Scientific time series from the same recorded states as the video."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"external": "#14766e", "none": "#1768ad", "gc": "#cc5600", "pd": "#674f98"}
    figure, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    axes[3].axhline(0, color="#af3025", linewidth=1, linestyle="--")
    for episode in episodes:
        a = episode.arrays
        color = colors[episode.config.exo]
        label = MODES[episode.config.exo].title()
        axes[0].plot(a["time_s"], np.degrees(a["lean_rad"]), label=label, color=color)
        axes[1].plot(a["time_s"], a["human_torque_nm"], color=color)
        axes[2].plot(a["time_s"], a["exo_applied_nm"].sum(axis=1), color=color)
        axes[3].plot(a["time_s"], 1000 * a["cop_margin_m"], color=color)
        first = episode.metrics["first_contact_violation_s"]
        if first is not None:
            axes[3].axvline(first, color=color, linestyle=":", label=f"{label} first violation {first:.3f} s")
    labels = ["Lean (deg)", "Human ankle (Nm)", "Device ankle (Nm)", "CoP margin (mm)"]
    for axis, label in zip(axes, labels, strict=True):
        axis.set_ylabel(label)
        axis.grid(color="#e4ebf1", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=0)
    axes[0].legend(ncol=len(episodes), frameon=False)
    if axes[3].get_legend_handles_labels()[0]:
        axes[3].legend(framealpha=0.9)
    axes[-1].set_xlabel("Simulation time (s)")
    config = episodes[0].config
    figure.suptitle(f"{config.profile}   /   {config.model} model   /   {config.duration_s:g} s")
    figure.savefig(output, dpi=160)
    plt.close(figure)
