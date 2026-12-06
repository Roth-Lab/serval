from datetime import datetime

import argparse
import json
import os
import pathlib
import pickle
import sys
import tifffile

from ray.util.dask import enable_dask_on_ray


import dask
import dask.dataframe as dd
import numpy as np
import ray

from serval.decode.pixel import (
    CosineOptimizedPixelDecoder,
    NearestNeigbourPixelDecoder,
    ScaledImagePixelDecoder,
)
from serval.decode.utils import get_imgs_hist, get_init_scaling_factors
from serval.image import ImageStack
from serval.pipeline import DaskDecodingPipeline

import serval.io.merlin
import serval.io.fishsim
import serval.transform

dask.config.set({"dataframe.query-planning": True})


def load_config(config_file):
    with open(config_file, "r") as file:
        config = json.load(file)
    return config


def main(config):
    decoder_type = config["decoder_type"]

    filter_outliers = config["filter_outliers"]
    
    penalty_entropy = config["penalty_entropy"]
    
    penalty_l2 = config["penalty_l2"]

    # Set to true to match the exact tiles used by MERLIN for optimization
    use_merlin_opt_tiles = config["use_merlin_opt_tiles"]

    # If not using MERLIN we can specify the number of images to use at each round of optimization
    # NOTE: Set to None to use whole dataset
    # NOTE: This has no effect if the use_merlin_opt_tiles flag is True
    fit_imgs_per_iter = config["fit_imgs_per_iter"]

    if not use_merlin_opt_tiles:
        print("Warning: To compare decoding method with Merlin, it is suggested to use Merlin Optimization Tiles.")

    if decoder_type == "scaled" and filter_outliers:
        print("Error: Serval Merlin (scaled decoder) requires filter outliers set to False.")
        sys.exit(1)

    if decoder_type == "cosine" and not filter_outliers:
        print("Warning: It is suggested to use filter outliers for Cosine decoder.")

    # Load up inputs from merlin run
    merlin_results_dir = pathlib.Path(config["merlin_results_dir"])

    codebook_file = merlin_results_dir.joinpath(config["codebook_file"])

    data_org_file = config.get("data_org_file")

    if data_org_file is not None:
        data_org_file = merlin_results_dir.joinpath(data_org_file)

    img_dir = pathlib.Path(config["img_dir"])

    # Specify where serval results go
    results_dir = pathlib.Path(config["results_dir"])

    results_dir.mkdir(parents=True, exist_ok=True)

    # Load up the data and metadata
    if config.get("simulated", False):
        dataset = serval.io.fishsim.FishsimDataset(codebook_file, img_dir)
    else:
        dataset = serval.io.merlin.MerlinDataset(codebook_file, data_org_file, img_dir)

    # Load images for experiment
    bead_imgs, spot_imgs = load_dataset_imgs(dataset, simulated=config.get("simulated", False))

    # Setup image transformations
    img_transforms = []

    # Load the fiducial transforms if apply_fiducial_alignment is True
    # apply_alignment means both fiducial alignment and chromatic correction
    
    # If key is missing, defaults to True. If key is defined as True, also True.
    apply_alignment = config.get("apply_fiducial_alignment", True)
    
    fiducial_transforms = None
    chromatic_corrector_option = None     # Conditional setting of chromatic_corrector_option
    
    if apply_alignment:
        fiducial_cache_dir = pathlib.Path(config.get("fiducial_transforms_dir", results_dir / "fiducial_transforms"))
    
        fiducial_transforms = load_fiducial_transforms(bead_imgs, fiducial_cache_dir)
    
        # Conditional setting of chromatic_corrector_option
        if decoder_type != "simple":
            chromatic_corrector_option = serval.transform.ChromaticCorrectionImageTransform(
                    dataset.data_org.bit_to_color_map,
                    min_area=5,
                    filter_outliers=filter_outliers,
                )

        img_transforms.append(
            serval.transform.FiducialAlignmentImageTransform(
            dataset.data_org.bit_to_round_map,
            fiducial_transforms,
            chromatic_corrector=chromatic_corrector_option,
            )
        )
    
    # Basic Preprocess is mandatory, regardless of Imaging Platform, and simulated/real.
    img_transforms.extend([
        serval.transform.HighPassImageTransform(sigma=2),
        serval.transform.DeconvoleImageTransform(filter_size=9, num_iters=10, sigma=1.2),
        serval.transform.LowPassImageTransform(sigma=1.0),
    ])

    # Load initial scaling factors
    #init_scaling_factors = load_init_scaling_factors(spot_imgs, img_transforms, results_dir)
    histogram_cache_dir = pathlib.Path(config.get("histograms_dir", results_dir.joinpath("histograms")))
    init_scaling_factors = load_init_scaling_factors(spot_imgs, img_transforms, histogram_cache_dir)

    # We added this line on May 22, 2024 since this is what the original Merlin does.
    nn = NearestNeigbourPixelDecoder(
        dataset.codebook,
        max_dist=0.5167,
        min_norm=1,
    )

    # Choose which type of decoder to use and initialize
    if decoder_type != "simple":
        if decoder_type == "scaled":
            decoder = ScaledImagePixelDecoder(
                dataset.codebook,
                nn,
                init_scaling_factors=init_scaling_factors,
                min_area=5,
            )

        elif decoder_type == "cosine":
            decoder = CosineOptimizedPixelDecoder(
                dataset.codebook,
                nn,
                max_size=int(1e5),
                min_area=5,
                max_area=12,
                init_scaling_factors=np.ones_like(init_scaling_factors),
                pre_scaling_factors=init_scaling_factors,
                penalty_entropy=penalty_entropy,
                penalty_l2=penalty_l2,
            )

        print(decoder.scaling_factors)

    elif decoder_type == "simple":
        decoder = nn

    else:
        print("Error: Invalid decoder type.")
        sys.exit(1)

    # Decide whether to use same tiles as MERLIN for optimization
    if use_merlin_opt_tiles:
        fit_imgs = load_merlin_fit_images(spot_imgs, merlin_results_dir)
    else:
        fit_imgs = None

    pipeline = DaskDecodingPipeline(decoder, img_transforms, fit_imgs=fit_imgs, fit_imgs_per_iter=fit_imgs_per_iter)

    if decoder_type != "simple":
        dask.compute(pipeline.fit(list(spot_imgs.values())))

        print(decoder.scaling_factors)

    # Save the trained decoder and transforms in case we need it later
    out_file = results_dir.joinpath("{}_fit.pkl".format(decoder_type))

    with open(out_file, "wb") as fh:
        pickle.dump({"decoder": decoder, "transforms": img_transforms}, fh)

    # To match MERLIN behaviour change the final low pass filter from sigma=1.0 used for training to sigma=0.6
    # for final decoding
    img_transforms.pop()

    img_transforms.append(serval.transform.LowPassImageTransform(sigma=0.6))

    # Update the decoder for final decoding
    if decoder_type != "cosine":
        decoder.decoder = NearestNeigbourPixelDecoder(
            dataset.codebook,
            max_dist=0.5167,
            min_norm=1,
        )

    pipeline = DaskDecodingPipeline(decoder, img_transforms)

    # Save preprocessed images (FISHsim-simulated or MERFISH) for AnglerFISH 
    if config.get("save_preprocessed_images", False):

        preprocessed_dir = results_dir / "preprocessed_images"
        
        preprocessed_dir.mkdir(parents=True, exist_ok=True)
    
        preprocessed_imgs = pipeline.transform(list(spot_imgs.values()))
    
        def save_preprocessed_image(img, out_file):
            tifffile.imwrite(out_file, img.imgs, photometric="minisblack")
    
        save_tasks = []
    
        for (fov, z), img in zip(spot_imgs.keys(), preprocessed_imgs):
    
            if config.get("simulated", False):
                filename = f"img_{fov:03d}.tif"
            else:
                filename = f"img_{fov:03d}_{z:02d}.tif"
    
            out_file = preprocessed_dir / filename
            save_tasks.append(dask.delayed(save_preprocessed_image)(img, out_file))
    
        print("Saving preprocessed images...")
        
        dask.compute(*save_tasks)
        
        print("Finished saving preprocessed images.")



    # TODO: To match the "Decode" task of Merlin we should support cropping here
    # Finally decode and save results
    spots_df = []

    for (fov, z), result in zip(spot_imgs.keys(), pipeline.predict(list(spot_imgs.values()))):
        s = result.spots

        s = s.assign(fov=fov, z=z)

        spots_df.append(s)

    spots_df = dd.from_delayed(spots_df)

    out_file = results_dir.joinpath("{}_spots.csv.gz".format(decoder_type))

    spots_df.to_csv(
        out_file,
        compression="gzip",
        index=False,
        single_file=True,
    )


def load_dataset_imgs(dataset, simulated=False):
    """Returns a pair of dictionaries for bead and spot images for the dataset.

    Returns
    -------
    bead_imgs: (dict) Keys are fov and values dask delayed images for fiducial beads
    spots_imgs: (dict) Keys are (fov, z) and values dask delayed images for spots
    """

    def load_bead_stack(fov):
        return ImageStack(dataset.get_fiducial_image_stack(fov), fov=fov)

    def load_spot_stack(fov, z):
        return ImageStack(dataset.get_primary_image_stack(fov, z), fov=fov, z=z)
    
    def load_fishsim_stack(fov):
        return ImageStack(dataset.get_primary_image_stack(fov), fov=fov, z=0)

    bead_imgs = {}
    spot_imgs = {}
    
    if simulated:
        # FISHsim: one N-bit TIFF stack per FOV
        for fov in dataset.data_org.fovs:
            spot_imgs[(fov, 0)] = dask.delayed(load_fishsim_stack)(fov)

    else:
        # MERlin: multiple imaging rounds and Z-slices
        for fov in dataset.data_org.fovs:
            bead_imgs[fov] = dask.delayed(load_bead_stack)(fov)
    
        for fov in dataset.data_org.fovs:
            for z in range(dataset.data_org.num_z_slices):
                spot_imgs[(fov, z)] = dask.delayed(load_spot_stack)(fov, z)

    return bead_imgs, spot_imgs


def load_fiducial_transforms(imgs, results_dir):
    """Load the fiducial transforms infered from bead images.

    This function will cache the fiducial transforms on disk.
    """

    def get_cache_file(fov):
        return cache_dir.joinpath("fov_{}.npy".format(fov))

    def compute_and_save_fiducial_transform(img, out_file):
        fiducial_transform = serval.transform.FiducialAlignmentImageTransform.get_fiducial_transforms(img, sigma=3)

        np.save(out_file, fiducial_transform)

    #cache_dir = results_dir.joinpath("fiducial_transforms")
    cache_dir = pathlib.Path(results_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)

    imgs_to_process = []

    for fov in imgs:
        if not get_cache_file(fov).exists():
            imgs_to_process.append(dask.delayed(compute_and_save_fiducial_transform)(imgs[fov], get_cache_file(fov)))

    dask.compute(imgs_to_process)

    fiducial_transforms = {}

    for fov in imgs:
        fiducial_transforms[fov] = np.load(get_cache_file(fov), allow_pickle=True)

    return fiducial_transforms


def load_init_scaling_factors(imgs, img_transforms, results_dir):
    """Load the initial scaling factors based on the transformed spots images.

    This function will cache the pixel intensity histograms on disk.
    """

    def get_cache_file(fov, z):
        return cache_dir.joinpath("fov_{fov}-z_{z}.npy".format(fov=fov, z=z))

    def compute_and_save_histograms(img, out_file):
        hist = get_imgs_hist(img, img_transforms)
    
        temp_file = out_file.with_suffix(".tmp.npy")
        np.save(temp_file, hist)
        os.replace(temp_file, out_file)

    #cache_dir = results_dir.joinpath("histograms")
    cache_dir = pathlib.Path(results_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)

    imgs_to_process = []

    for fov, z in imgs:
        cache_file = get_cache_file(fov, z)
    
        if cache_file.exists():
            try:
                np.load(cache_file, allow_pickle=True)
                continue
            except (ValueError, OSError, EOFError):
                print(f"Corrupted histogram: {cache_file}")
    
        imgs_to_process.append(dask.delayed(compute_and_save_histograms)(imgs[(fov, z)], cache_file))
    
    dask.compute(imgs_to_process)

    keys = list(imgs.keys())

    hists = np.load(get_cache_file(*keys[0]), allow_pickle=True)

    for fov, z in keys[1:]:
        hists += np.load(get_cache_file(fov, z), allow_pickle=True)

    return get_init_scaling_factors(hists)


def load_merlin_fit_images(imgs, merlin_results_dir):
    def get_num_iters():
        return len(list(merlin_results_dir.glob("Optimize*")))

    def get_num_tiles_per_iter():
        return len(list(merlin_results_dir.joinpath("Optimize1").glob("select_frame_*.npy")))

    num_iters = get_num_iters()

    num_tiles_per_iter = get_num_tiles_per_iter()

    fit_imgs = []

    for i in range(num_iters):
        round_imgs = []

        for j in range(num_tiles_per_iter):
            file_name = merlin_results_dir.joinpath("Optimize{}".format(i + 1), "select_frame_{}.npy".format(j))

            fov, z = np.load(file_name)

            round_imgs.append(imgs[(fov, z)])

        fit_imgs.append(round_imgs)

    # print(len(fit_imgs), len(fit_imgs[0]))

    return fit_imgs


def execute_with_ray(config, default_cpus=4, default_mem=2):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Use local Windows directories for Ray
    ray_root = pathlib.Path.home() / "ray_work"

    temp_dir = ray_root / "tmp"
    object_spilling_dir = ray_root / "spill" / timestamp

    # Create directories if they do not exist
    temp_dir.mkdir(parents=True, exist_ok=True)
    object_spilling_dir.mkdir(parents=True, exist_ok=True)

    ray.init(
        num_cpus=default_cpus,
        object_store_memory=int(default_mem * 10**9),
        _temp_dir=str(temp_dir),
        object_spilling_directory=str(object_spilling_dir),
    )

    enable_dask_on_ray()

    try:
        main(config)
    finally:
        ray.shutdown()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the main script with a configuration file.")
    parser.add_argument("config_file", type=str, help="Path to the JSON configuration file.")
    args = parser.parse_args()

    config = load_config(args.config_file)
    execute_with_ray(config)
