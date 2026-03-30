import os
import re
import time
import pytest
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preparation.utils import create_data_paths, logging
from src.preparation.maps import TUMOR_MAP
from src.visualization.visualize5 import VTKProcessor

from main import parse_args, create_vtk, create_nifti, segment, execute_pipeline



def iterate_images_and_tumors(vtk_processor, images_range):
    """
    Generator to iterate over images and tumors for a given range.
    Yields tuples of (image, tumor_index).
    """
    for scan in images_range:
        vtk_processor.args.image = f"1.{scan}"
        tumor_count = TUMOR_MAP.get(vtk_processor.args.image, 0)

        if tumor_count == 0:
            continue

        for tumor in range(1, tumor_count + 1):
            yield vtk_processor.args.image, tumor

@pytest.fixture
def vtk_processor():
    """Fixture to provide a VTKProcessor instance for tests."""
    custom_args = [
        "-d", "2.5",
        "-l", "100",
        "-t", "1",
        "-i", "1.1",
        "-nss"
    ]
    args = parse_args(custom_args)
    return VTKProcessor(args)

# ----------------------------------------
# Tests
# ----------------------------------------

def test_all_lengths(vtk_processor):
    """
    Test the pipeline with varying lengths for all scans.
    """
    lengths = [80, 90, 100, 110, 120]
    log_file_name = "f-lengths-test"
    vtk_processor.args.noscreenshots = True

    for image, tumor in iterate_images_and_tumors(vtk_processor, range(1, 6)):

        if tumor > 1:  # Process only the first tumor
            continue

        _, _, converted = create_data_paths(image)

        vtk_processor.args.image = image
        vtk_processor.args.tumorindex = tumor
        for length in lengths:
            vtk_processor.args.length = length
            vtk_processor.process_and_render_vtks(
                folder_path=converted,
                new_log_entry=True,
                log_file_name=log_file_name
            )

    log_path = f"./logs/{log_file_name}.txt"
    assert os.path.exists(log_path), f"Log file {log_file_name} was not created."

    with open(log_path, "r") as file:
        log_data = file.read()

    assert "length" in log_data.lower(), "Length data missing in logs."

def test_all_diameters(vtk_processor):
    """
    Test the pipeline with varying diameters for all scans.
    """
    diameters = [1.0, 2.0, 3.0, 4.0, 5.0]
    log_file_name = "f-diameters-test"
    vtk_processor.args.noscreenshots = True

    for image, tumor in iterate_images_and_tumors(vtk_processor, range(1, 6)):

        if tumor > 1:  # Process only the first tumor
            continue

        _, _, converted = create_data_paths(image)
        vtk_processor.args.image = image
        vtk_processor.args.tumorindex = tumor
        for diameter in diameters:
            vtk_processor.args.diameter = diameter
            vtk_processor.process_and_render_vtks(
                folder_path=converted,
                new_log_entry=True,
                log_file_name=log_file_name
            )

    log_path = f"./logs/{log_file_name}.txt"
    assert os.path.exists(log_path), f"Log file {log_file_name} was not created."

    with open(log_path, "r") as file:
        log_data = file.read()

    assert "diameter" in log_data.lower(), "Diameter data missing in logs."

'''
def test_log_metrics(vtk_processor):
    """
    Validate metrics in logs (e.g., percentages, area sizes).
    """
    log_file_name = "metric-validation-test"
    vtk_processor.args.diameter = 2.5
    vtk_processor.args.length = 100

    for image, tumor in iterate_images_and_tumors(vtk_processor, range(1, 2)):  # Only test one image and tumor
        _, _, converted = create_data_paths(image)

        vtk_processor.args.image = image
        vtk_processor.args.tumorindex = tumor
        vtk_processor.process_and_render_vtks(
            folder_path=converted,
            new_log_entry=True,
            log_file_name=log_file_name
        )

    log_path = f"./logs/{log_file_name}.txt"
    assert os.path.exists(log_path), f"Log file {log_file_name} was not created."

    with open(log_path, "r") as file:
        log_data = file.read()

    percentages = re.findall(r"(\d+\.\d+)%", log_data)
    assert all(0.0 <= float(p) <= 100.0 for p in percentages), "Percentage out of range."

    areas = re.findall(r"area size: (\d+\.\d+)cm²", log_data)
    assert all(float(a) > 0 for a in areas), "Invalid area size."
'''

def test_runtime(vtk_processor):
    """
    Compare the runtime of 'check_line_intersection' and 'check_line_intersection_obb'
    across 5 images and all tumors, for variable lengths.
    """
    log_file_name = "f-runtime-test"
    vtk_processor.args.noscreenshots = True
    lengths = [80, 85, 90, 95, 100]

    runtimes = {
        "check_line_intersection": [],
        "check_line_intersection_obb": []
    }

    for image in range(1, 6):  # Loop over 5 images
        _, _, converted = create_data_paths(f"1.{image}")

        vtk_processor.args.image = f"1.{image}"

        # Decimate skin for the entire image
        print(f"\nDecimating skin for image {image}...")
        create_vtk(vtk_processor.args, log_file_name="decimation", new_log_entry=True, decimation_factor=0.1)

        for tumor in range(1, TUMOR_MAP.get(vtk_processor.args.image, 0) + 1):  # Loop over tumors

            if tumor > 1:  # Process only the first tumor
                continue

            vtk_processor.args.tumorindex = tumor

            for length in lengths:
                vtk_processor.args.length = length

                # Test with OBB collision method (Default)
                vtk_processor.set_collision_method("obb")
                start_time = time.time()
                vtk_processor.process_and_render_vtks(
                    folder_path=converted,
                    new_log_entry=True,
                    log_file_name=f"{log_file_name}-obb"
                )
                runtimes["check_line_intersection_obb"].append(time.time() - start_time)

                # Test with Classic collision method
                vtk_processor.set_collision_method("classic")
                start_time = time.time()
                vtk_processor.process_and_render_vtks(
                    folder_path=converted,
                    new_log_entry=True,
                    log_file_name=f"{log_file_name}-classic"
                )
                runtimes["check_line_intersection"].append(time.time() - start_time)

        # Restore full-resolution VTK files after processing all tumors for the image
        print(f"\nRestoring original resolution for image {image}...")
        create_vtk(vtk_processor.args, log_file_name="restore", new_log_entry=True, decimation_factor=1.0)

def test_total_execution_time(vtk_processor):
    """
    Test the total execution time of the entire pipeline for multiple datasets.
    Logs the execution time for each image and tumor combination for analysis.
    """
    log_file_name = "f-total-execution-time"
    vtk_processor.args.noscreenshots = True

    for image in range(1, 6): 
        vtk_processor.args.image = f"1.{image}"
        vtk_processor.args.tumorindex = 1  
        vtk_processor.args.dicompath = f"D:\\segmentations\\3Dircadb\\3Dircadb{vtk_processor.args.image}\\PATIENT_DICOM"

        execute_pipeline(vtk_processor.args, log_file_name=log_file_name)

