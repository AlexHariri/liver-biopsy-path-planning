import sys
import os
import time
import numpy as np
import argparse
import re

sys.path.append(os.path.abspath("src"))

from preparation.dicom_to_nifti import convert_dicom_series_to_nifti
from preparation.nifti_to_vtk import nifti_to_vtk
from preparation.utils import logging, create_data_paths
from preparation.maps import TUMOR_MAP
from segmentation.segment import segment_nifti
from visualization.visualize5 import VTKProcessor

# ----------------------------------------
# ARGUMENT PARSING
# ----------------------------------------

def parse_tuple3D(string):
    if string is None:
        return None
    try:
        t = tuple(map(float, string.split(',')))
        if len(t) != 3:
            raise argparse.ArgumentTypeError("Tuple size must be 3.")
        return t
    except ValueError:
        raise argparse.ArgumentTypeError("Tuple must be comma-separated numbers.")

def parse_args(custom_args=None):
    """
    Parse command-line arguments, optionally allowing a custom list of arguments
    for testing purposes.
    """
    parser = argparse.ArgumentParser(description="Visualization script with optional parameters")
    parser.add_argument("-dicom", "--dicompath", type=str, default=None, help="Path to DICOM directory")
    # group = parser.add_mutually_exclusive_group(required=True)
    parser.add_argument("-t", "--tumorindex", type=int, default=None, help="Index of tumor to target (starting from 1. default: 1)")
    parser.add_argument("-tp", "--targetpoint", type=parse_tuple3D, default=None, help="3D tuple with coordinates of target (in mm). Specify as comma-separated numbers. Cannot be used together with -t/--tumorindex")
    parser.add_argument("--bench", action="store_true", help="Benchmark collision methods (obb vs numpy) on same inputs")
    parser.add_argument("--bench_repeats", type=int, default=1, help="Repeats per method (best time is used)")
    parser.add_argument("--bench_warmup", type=int, default=200, help="Warmup checks before timing")
    parser.add_argument("-d", "--diameter", type=float, default=2.5, help="Diameter of the needle for proximity threshold")
    parser.add_argument("-l", "--length", type=float, default=100.0, help="Length of the needle for threshold distance")
    parser.add_argument("-v", "--visualize", action="store_true", help="Choose to visualize the scan")
    parser.add_argument("-nc", "--nocollisions", action="store_true", help="Skip calculating collisions")
    parser.add_argument("-sp", "--spacing", type=parse_tuple3D, default=None, help="Voxel spacing used for resampling of the input DICOM data or None for using the orginal spacing (default). Specify as comma-separated numbers.") #(3, 3, 3)
    parser.add_argument("-nds", "--no_downsample_to_default_spacing", action="store_true", help="No down sampling to default spacing (3, 3, 3)") #(3, 3, 3)
    parser.add_argument("-nss", "--noscreenshots", action="store_true", help="Skip taking screenshots")
    parser.add_argument("-i", "--image", type=str, default="1.1", help="Image ID as string")
    parser.add_argument("-p", "--polygons", action="store_true", help="Use polygons for skin mesh coloring")
    parser.add_argument("-pro", "--process_and_render_only", action="store_true", help="Use polygons for skin mesh coloring")
    parser.add_argument("-x3d", "--write_x3d", action="store_true", help="Write x3d scene")
    parser.add_argument("-mitk", "--write_mitkscene", action="store_true", help="Write mitk scene")
    parser.add_argument(
        "-cm", "--collision_method",
        choices=["classic", "obb", "numpy"],
        default="obb",
        help="Collision method: 'classic', 'obb' (default), or 'numpy'"
    )
    # Use the custom arguments if provided (e.g., in tests); otherwise, use sys.argv
    return parser.parse_args(custom_args)

# ----------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------

def count_tumors(image):
    converted_path = f"./data/converted/{image}"
    if not os.path.exists(converted_path):
        raise FileNotFoundError(f"Directory for image {image} does not exist.")
    return sum(1 for file in os.listdir(converted_path) if file.startswith("livertumor_") and file.endswith(".vtk"))

def generate_tumor_map():
    converted_base_path = "./data/converted"
    tumor_map = {scan: count_tumors(scan) for scan in os.listdir(converted_base_path) if os.path.isdir(os.path.join(converted_base_path, scan))}

    maps_dir = "./preparation"
    maps_file_path = os.path.join(maps_dir, "maps.py")

    # Ensure the `preparation` directory exists
    os.makedirs(maps_dir, exist_ok=True)

    # Write or update the TUMOR_MAP in maps.py
    if os.path.exists(maps_file_path):
        with open(maps_file_path, "r+", encoding="utf-8") as maps_file:
            content = maps_file.read()
            if "TUMOR_MAP" in content:
                content = re.sub(r"TUMOR_MAP\s*=\s*{.*?}", f"TUMOR_MAP = {tumor_map}", content, flags=re.DOTALL)
                maps_file.seek(0)
                maps_file.write(content)
                maps_file.truncate()
            else:
                maps_file.write(f"\nTUMOR_MAP = {tumor_map}\n")
    else:
        with open(maps_file_path, "w", encoding="utf-8") as maps_file:
            maps_file.write(f"TUMOR_MAP = {tumor_map}\n")

def log_task(task_id, args=None, log_file_name="log", func=None):
    """
    Log execution of a task with timing, encapsulating the function call.
    
    Args:
        task_id (str): Identifier for the task.
        args (argparse.Namespace, optional): Arguments for logging.
        log_file_name (str, optional): Log file name.
        func (callable): The function to be executed and logged.
    """
    start_time = time.time()
    if func:
        func()
    end_time = time.time()
    logging(start_time, end_time, task_id, args=args, log_file_name=log_file_name)

def render_callback(log_file_name):
    return lambda args: process_and_render(args, log_file_name=log_file_name, new_log_entry=True)

def process_scans(scans, args, callback, collision_method="obb", lengths=None, diameters=None):
    """
    Iterate over scans, lengths, and diameters to process VTK files.
    """
    lengths = lengths or [args.length]
    diameters = diameters or [args.diameter]

    for scan in scans:
        args.image = f"1.{scan}"
        tumor_count = TUMOR_MAP.get(args.image, 0)

        if tumor_count == 0:
            print(f"Skipping scan {args.image} due to no tumors.")
            continue

        for tumor in range(1, tumor_count + 1):
            args.tumorindex = tumor
            processor = VTKProcessor(args)

            # Explicitly set the collision method
            processor.set_collision_method(collision_method)

            for length in lengths:
                args.length = length
                for diameter in diameters:
                    args.diameter = round(diameter, 1)
                    callback(processor)


# ----------------------------------------
# MAIN FUNCTIONS
# ----------------------------------------

def create_nifti(args, log_file_name="log", new_log_entry=False):
    """Convert DICOM to NIfTI."""
    print("\nCREATING NIFTI... \n")
    raw, _, _ = create_data_paths(args.image)
    log_task(
        "task-1",
        args=args if new_log_entry else None,
        log_file_name=log_file_name,
        func=lambda: convert_dicom_series_to_nifti(raw, args)
    )

def segment(args, log_file_name="log", new_log_entry=False):
    """Perform segmentation on NIfTI data."""
    print("\nSEGMENTING NIFTI... \n")
    file_name = "output.nii.gz"
    raw, processed, _ = create_data_paths(args.image)

    tasks = [
        ("task-2", "total", True),
        ("task-3", "liver_vessels", False),
        ("task-4", "body", False)
    ]

    for task_id, segment_type, fast in tasks:
        log_task(
            task_id,
            args=args if new_log_entry else None,
            log_file_name=log_file_name,
            func=lambda: segment_nifti(
                raw,
                os.path.join(processed, segment_type),
                file_name,
                segment_type,
                skin=(segment_type == "body"),
                fast=fast
            )
        )

def create_vtk(args, log_file_name="log", new_log_entry=False, decimation_factor=1.0):
    """Generate VTK files from segmented NIfTI data."""
    print("\nCREATING VTKs... \n")
    _, processed, converted = create_data_paths(args.image)

    for task_id, vtk_type in [("task-6", "total"), ("task-7", "liver_vessels"), ("task-8", "body")]:
        log_task(
            task_id,
            args=args if new_log_entry else None,
            log_file_name=log_file_name,
            func=lambda: nifti_to_vtk(
                os.path.join(processed, vtk_type, "output.nii.gz"),
                converted,
                args,
                structure_type=vtk_type,
                decimation_factor=decimation_factor
            ),
        )

def process_and_render(args, collision_method="obb", log_file_name="log", new_log_entry=False):
    _, _, converted = create_data_paths(args.image)

    processor = VTKProcessor(args)

    # Benchmark Mode: fair comparison on SAME inputs
    if getattr(args, "bench", False):
        return processor.benchmark_collision_methods(
            folder_path=converted,
            methods=("obb", "numpy"),
            warmup=args.bench_warmup,
            repeats=args.bench_repeats,
            log_file_name="benchmark",
        )

    # Normal Mode
    processor.set_collision_method(collision_method)
    processor.process_and_render_vtks(
        folder_path=converted,
        new_log_entry=new_log_entry,
        log_file_name=log_file_name
    )

def execute_pipeline(args, log_file_name="log"):
    """Run the full pipeline from DICOM to visualization."""
    log_task(
        "task-14",
        log_file_name=log_file_name,
        func=lambda: (
            create_nifti(args, log_file_name=log_file_name, new_log_entry=True),
            segment(args, log_file_name=log_file_name),
            create_vtk(args, log_file_name=log_file_name),
            process_and_render(args, collision_method=args.collision_method, log_file_name=log_file_name)
        )
    )

# ----------------------------------------
# CUSTOM SETUPS
# ----------------------------------------

def generate_screenshots(args):
    """ creates screenshots for every image and all tumors with the properties defined below """
    args.length = 90
    args.diameter = 5
    args.nocollisions = False
    process_scans(
        scans=range(1, 21),
        args=args,
        callback=render_callback("screenshots"),
    )


if __name__ == "__main__":
    #args = parse_args("--dicompath data/raw/PATIENT_DICOM -i 1.1 -v -pro".split())
    #args = parse_args("--dicompath data/raw/PATIENT_DICOM -i 1.1 -v -tp 80,80,80 -pro".split())
    #args = parse_args("--dicompath data/raw/PATIENT_DICOM -i 1.1 -v -pro -cm=numpy".split())    
    #args = parse_args("--dicompath data/raw/PATIENT_DICOM -i 1.1 -v -ds -pro".split())    
    args = parse_args()
    #args = parse_args("--dicompath data/raw/native1.4 -i 1.4 -v -t 2 -ds -pro -cm=numpy".split())
    
    # Basic validation of essential arguments
    if not args.dicompath or not os.path.exists(args.dicompath):
        print("Error: Please provide a valid path to DICOM data using -dicom.")
        print("Example: python main.py -dicom /path/to/dicom -i '1.1' -v")
        sys.exit(1)
        
    if not args.image:
        print("Error: Please provide an image identifier using -i.")
        print("Example: python main.py -dicom /path/to/dicom -i '1.1' -v")
        sys.exit(1)

    if args.no_downsample_to_default_spacing:
        print(f"--no_downsample_to_default_spacing specified and --spacing not set. Will use original spacing.")
        print(f"WARNING: This may lead to stair artifacts if 'fast' mode is used for segmentation.")
    else:
        if args.spacing is None:
            args.spacing = (3, 3, 3)
            print(f"--no_downsample_to_default_spacing not specified. --spacing={args.spacing} will be used.")
        else:
            print(f"Will resample to --spacing={args.spacing}.")

    if args.targetpoint is None:
        if args.tumorindex is None:
            args.tumorindex = 1
            print("Neither -t nor -tp specified. Using center of tumor 1 as target.")
            args.targetstr = str(args.tumorindex)
    else:
        if args.tumorindex is not None:
            print(f"Error: Conflicting arguments: Both --tagetpoint and --tumor are not None. Please choose one.")
            sys.exit(2)
        args.targetstr = str(args.targetpoint)

    if args.spacing is not None and np.any(np.array(args.spacing) < np.array((3,3,3))):
        print(f"WARNING: {args.spacing} < (3,3,3) may lead to stair artifacts if 'fast' mode is used for segmentation.")

    # Generate the tumor map once for the dataset (if needed)
    # This ensures that the code knows how many tumors are present for the given scans.
    try:
        generate_tumor_map()
    except FileNotFoundError:
        print("Note: No converted data found yet. The pipeline will generate necessary directories.")
        # This error is non-critical at startup since we will generate data after running the pipeline.

    if not args.process_and_render_only:
        # Run the full pipeline: Convert → Segment → VTK → Visualize
        # Users can adjust parameters via command-line flags (e.g., --length, --diameter, etc.)
        print("Running the full pipeline...")
        execute_pipeline(args)
        print("Pipeline execution complete. Check the data/, images/, and logs/ directories for outputs.")
    else:
        # For users who want to run additional tests or experiments, they can uncomment:
        process_and_render(args, collision_method=args.collision_method, new_log_entry=True) # used when data is already segmented and converted
        # generate_screenshots(args)
