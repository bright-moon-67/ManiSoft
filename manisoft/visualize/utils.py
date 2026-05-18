import os
from pathlib import Path
from typing import List, Optional

from moviepy import ImageSequenceClip


def create_video(
    source_dir: str,
    output_file: str = "output_basic.mp4",
    fps: int = 30,
    img_format: str = "png",
    img_suffixes: Optional[List[str]] = None,
) -> None:
    """
    MoviePy Basic Version: Compose images into a video (no audio)
    
    Args:
        source_dir: Path to the folder containing images to be composed
        output_file: Output video path (recommended to use .mp4 suffix for best compatibility)
        fps: Video frame rate (default 30, meaning 30 images displayed per second)
        img_format: Image format (e.g., "png", "jpg"), takes priority over img_suffixes
        img_suffixes: Optional: Support for multiple image formats (e.g., [".png", ".jpg"]), 
                      takes effect only when img_format is None
    """
    source_path = Path(source_dir)
    if not source_path.exists() or not source_path.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {source_dir}")

    if img_format:
        img_suffixes = [f".{img_format.lower()}"]
    else:
        if not img_suffixes or not isinstance(img_suffixes, list):
            raise ValueError(
                "Either img_format or img_suffixes must be specified (e.g., ['.png', '.jpg'])"
            )

    img_paths = []
    for suffix in img_suffixes:
        img_paths.extend(list(source_path.glob(f"*{suffix}")))

    if not img_paths:
        suffix_str = ", ".join(img_suffixes)
        raise ValueError(
            f"No images in {suffix_str} format found in {source_dir}"
        )

    def extract_num_from_filename(file_path: Path) -> int:
        filename = file_path.stem  # Filename without suffix (e.g., "img_001")
        num_str = "".join(filter(str.isdigit, filename))
        return int(
            num_str
        ) if num_str else 0  # Return 0 if no numbers (appears first)

    sorted_img_paths = sorted(img_paths, key=extract_num_from_filename)
    sorted_img_str = [str(path) for path in sorted_img_paths]

    clip = ImageSequenceClip(sorted_img_str, fps=fps)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    clip.write_videofile(
        str(output_path),
        codec="libx264" if output_path.suffix.lower() == ".mp4" else
        "mpeg4",  # Use libx264 for MP4 as priority
        audio=False,  # No audio in basic version
        preset=
        "medium",  # Balance between encoding speed/quality (slow = better quality but slower, fast = opposite)
        logger=None  # Disable MoviePy's built-in logger (avoid redundant output)
    )

    output_abs = os.path.abspath(output_file)
    print(f"✅ Video composition completed!")
    print(f"📁 Output path: {output_abs}")
    print(
        f"🎞️  Video info: {clip.size[0]}x{clip.size[1]} resolution, {fps} FPS"
    )
