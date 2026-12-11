"""CLI: Render a short ~15s tracking verification clip (Milestone 1 verification)."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

from PIL import Image

from soccer_pass.data import DEFAULT_RAW_DIR, iter_canonical_frames, load_match_metadata
from soccer_pass.viz import RenderConfig, TacticalPitchRenderer, encode_mp4_from_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a ~15s tracking verification clip.")
    parser.add_argument("--match-id", type=str, default="1886347")
    parser.add_argument("--start-frame", type=int, default=40)
    parser.add_argument("--duration-sec", type=float, default=15.0)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/demos/tracking_verify_15s.mp4"),
    )
    parser.add_argument(
        "--save-preview-frame",
        type=Path,
        default=Path("artifacts/demos/tracking_verify_preview.png"),
    )
    args = parser.parse_args()

    match_dir = args.raw_dir / args.match_id
    meta, _ = load_match_metadata(match_dir)
    n_frames = int(round(args.duration_sec * meta.fps))
    end_frame = args.start_frame + n_frames - 1

    renderer = TacticalPitchRenderer(
        RenderConfig(title=f"CANONICAL TRACKING VERIFICATION  ·  {meta.home_team.acronym} vs {meta.away_team.acronym}")
    )
    styles = meta.team_styles_map()
    score_txt = f"{meta.home_team.acronym} {meta.score[0]}-{meta.score[1]} {meta.away_team.acronym}" if meta.score else None

    trail: deque[tuple[float, float]] = deque(maxlen=8)
    saved_preview = False

    def frame_gen():
        nonlocal saved_preview
        for idx, fs in enumerate(
            iter_canonical_frames(match_dir, frame_range=(args.start_frame, end_frame))
        ):
            if fs.ball is not None:
                trail.append((fs.ball.x, fs.ball.y))
            img = renderer.render(
                fs,
                pass_probs=None,
                team_styles=styles,
                ball_trail=list(trail),
                subtitle=f"Match {meta.match_id}",
                score_text=score_txt,
            )
            if not saved_preview and idx == 15:
                args.save_preview_frame.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(args.save_preview_frame)
                saved_preview = True
            yield img

    out = encode_mp4_from_frames(frame_gen(), args.output, fps=meta.fps)
    print(f"Rendered {n_frames} tracking frames ({args.duration_sec:.1f}s) -> {out}")
    if saved_preview:
        print(f"Saved preview frame -> {args.save_preview_frame}")


if __name__ == "__main__":
    main()
