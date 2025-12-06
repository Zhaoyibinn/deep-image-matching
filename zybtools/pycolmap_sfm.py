import argparse
import logging
from pathlib import Path

import enlighten
import pycolmap

logger = logging.getLogger("dim")


def incremental_mapping_with_pbar(database_path, image_path, sfm_path, pipeline_options):
    image_dir = Path(image_path)
    image_suffixes = {
        ".jpg",
        ".jpeg",
        ".png",
        ".tif",
        ".tiff",
        ".bmp",
        ".gif",
        ".pnm",
        ".pgm",
        ".ppm",
        ".webp",
        ".exr",
        ".dng",
        ".cr2",
        ".nef",
        ".arw",
        ".rw2",
        ".orf",
        ".raf",
        ".srw",
        ".pef",
    }
    num_images = sum(
        1
        for file_path in image_dir.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in image_suffixes
    )
    # Fall back to counting every file to keep the progress bar usable for uncommon formats.
    if num_images == 0:
        num_images = sum(1 for file_path in image_dir.iterdir() if file_path.is_file())
    with enlighten.Manager() as manager:
        with manager.counter(total=num_images, desc="Images registered:") as pbar:
            pbar.update(0, force=True)
            reconstructions = pycolmap.incremental_mapping(
                database_path,
                image_path,
                sfm_path,
                pipeline_options,
                initial_image_pair_callback=lambda: pbar.update(2),
                next_image_callback=lambda: pbar.update(1),
            )
    return reconstructions


def run(database_path: Path, image_dir: Path, sfm_dir: Path):
    pipeline_options = pycolmap.IncrementalPipelineOptions()
    pipeline_options.ba_refine_focal_length = True
    pipeline_options.ba_refine_principal_point = True
    pipeline_options.ba_refine_extra_params = True
    # pipeline_options.max_num_models = 1
    

    # pipeline_options.min_num_matches = 1
    # pipeline_options.min_focal_length_ratio = 0.0
    # pipeline_options.max_focal_length_ratio = 100.0
    pipeline_options.ba_local_max_num_iterations = 25
    pipeline_options.ba_global_max_num_iterations = 40
    # pipeline_options.ba_global_frames_ratio = 1.01
    # pipeline_options.ba_global_points_ratio = 1.01



    sfm_dir.mkdir(parents=True, exist_ok=True)

    reconstructions = incremental_mapping_with_pbar(
        str(database_path), str(image_dir), str(sfm_dir), pipeline_options
    )

    logger.info(f"Reconstructed {len(reconstructions)} model(s).")

    largest_index = None
    largest_num_images = 0
    for index, rec in reconstructions.items():
        num_images = rec.num_reg_images()
        if num_images > largest_num_images:
            largest_index = index
            largest_num_images = num_images
    assert largest_index is not None
    logger.info(
        f"Largest model is #{largest_index} with {largest_num_images} images."
    )

    for index, model in reconstructions.items():
        reconstruction_dir = sfm_dir / f"{index}"
        model.write_text(str(reconstruction_dir))


def main():
    parser = argparse.ArgumentParser(
        description="Run pycolmap incremental reconstruction with fixed intrinsics."
    )
    parser.add_argument("--database_path", type=Path, help="Path to COLMAP database.db")
    parser.add_argument("--image_dir", type=Path, help="Directory containing images")
    parser.add_argument(
        "--sfm_dir", type=Path, help="Output directory where reconstructions are saved"
    )
    args = parser.parse_args()
    run(args.database_path, args.image_dir, args.sfm_dir)


if __name__ == "__main__":
    main()

