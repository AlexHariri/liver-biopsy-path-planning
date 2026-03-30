import nibabel as nib
import vtk
import os
import numpy as np
from vtk.util import numpy_support # type: ignore
from tqdm import tqdm
from preparation.utils import timed_function
from concurrent.futures import ThreadPoolExecutor
from vtkmodules.vtkFiltersCore import vtkDecimatePro


LABEL_MAP3 = {
    1: "skin",
}

LABEL_MAP2 = {
    1: "venacava",
    2: "liver_tumor",
}

LABEL_MAP = {
    1: "spleen",
    2: "kidney_right",
    3: "kidney_left",
    4: "gallbladder",
    5: "liver",
    6: "stomach",
    7: "pancreas",
    8: "adrenal_gland_right",
    9: "adrenal_gland_left",
    10: "lung_upper_lobe_left",
    11: "lung_lower_lobe_left",
    12: "lung_upper_lobe_right",
    13: "lung_middle_lobe_right",
    14: "lung_lower_lobe_right",
    15: "esophagus",
    16: "trachea",
    17: "thyroid_gland",
    18: "small_bowel",
    19: "duodenum",
    20: "colon",
    21: "urinary_bladder",
    22: "prostate",
    23: "kidney_cyst_left",
    24: "kidney_cyst_right",
    25: "sacrum",
    26: "vertebrae_S1",
    27: "vertebrae_L5",
    28: "vertebrae_L4",
    29: "vertebrae_L3",
    30: "vertebrae_L2",
    31: "vertebrae_L1",
    32: "vertebrae_T12",
    33: "vertebrae_T11",
    34: "vertebrae_T10",
    35: "vertebrae_T9",
    36: "vertebrae_T8",
    37: "vertebrae_T7",
    38: "vertebrae_T6",
    39: "vertebrae_T5",
    40: "vertebrae_T4",
    41: "vertebrae_T3",
    42: "vertebrae_T2",
    43: "vertebrae_T1",
    44: "vertebrae_C7",
    45: "vertebrae_C6",
    46: "vertebrae_C5",
    47: "vertebrae_C4",
    48: "vertebrae_C3",
    49: "vertebrae_C2",
    50: "vertebrae_C1",
    51: "heart",
    52: "aorta",
    53: "pulmonary_vein",
    54: "brachiocephalic_trunk",
    55: "subclavian_artery_right",
    56: "subclavian_artery_left",
    57: "common_carotid_artery_right",
    58: "common_carotid_artery_left",
    59: "brachiocephalic_vein_left",
    60: "brachiocephalic_vein_right",
    61: "atrial_appendage_left",
    62: "superior_vena_cava",
    63: "inferior_vena_cava",
    64: "portal_vein_and_splenic_vein",
    65: "iliac_artery_left",
    66: "iliac_artery_right",
    67: "iliac_vena_left",
    68: "iliac_vena_right",
    69: "humerus_left",
    70: "humerus_right",
    71: "scapula_left",
    72: "scapula_right",
    73: "clavicula_left",
    74: "clavicula_right",
    75: "femur_left",
    76: "femur_right",
    77: "hip_left",
    78: "hip_right",
    79: "spinal_cord",
    80: "gluteus_maximus_left",
    81: "gluteus_maximus_right",
    82: "gluteus_medius_left",
    83: "gluteus_medius_right",
    84: "gluteus_minimus_left",
    85: "gluteus_minimus_right",
    86: "autochthon_left",
    87: "autochthon_right",
    88: "iliopsoas_left",
    89: "iliopsoas_right",
    90: "brain",
    91: "skull",
    92: "rib_left_1",
    93: "rib_left_2",
    94: "rib_left_3",
    95: "rib_left_4",
    96: "rib_left_5",
    97: "rib_left_6",
    98: "rib_left_7",
    99: "rib_left_8",
    100: "rib_left_9",
    101: "rib_left_10",
    102: "rib_left_11",
    103: "rib_left_12",
    104: "rib_right_1",
    105: "rib_right_2",
    106: "rib_right_3",
    107: "rib_right_4",
    108: "rib_right_5",
    109: "rib_right_6",
    110: "rib_right_7",
    111: "rib_right_8",
    112: "rib_right_9",
    113: "rib_right_10",
    114: "rib_right_11",
    115: "rib_right_12",
    116: "sternum",
    117: "costal_cartilages",
}


def decimate_mesh(mesh, reduction_factor):
    """
    Apply VTK DecimatePro to reduce polygon count.
    """
    decimate = vtkDecimatePro()
    decimate.SetInputData(mesh)
    decimate.SetTargetReduction(reduction_factor)  # Reduction percentage (0.7 means 70% reduced)
    decimate.PreserveTopologyOn()
    decimate.Update()
    return decimate.GetOutput()

def smooth_mesh(poly_data, relaxation_factor):
    smooth_filter = vtk.vtkSmoothPolyDataFilter()
    smooth_filter.SetInputData(poly_data)
    smooth_filter.SetNumberOfIterations(7)
    smooth_filter.SetRelaxationFactor(relaxation_factor)
    smooth_filter.FeatureEdgeSmoothingOff()
    smooth_filter.BoundarySmoothingOn()
    smooth_filter.Update()

    return smooth_filter.GetOutput()

def create_mesh_with_marching_cubes(vtk_img):
    marching_cubes = vtk.vtkDiscreteMarchingCubes()
    marching_cubes.SetInputData(vtk_img)
    marching_cubes.Update()

    return marching_cubes.GetOutput()

def subdivide_mesh(poly, n=2):
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.Update()

    sub = vtk.vtkLinearSubdivisionFilter()
    sub.SetInputConnection(tri.GetOutputPort())
    sub.SetNumberOfSubdivisions(n)
    sub.Update()

    return sub.GetOutput()

def split_connected_components(vtk_path, label_name, filename="liver_tumor.vtk"):
    """
    Split connected components in a VTK file into separate files.
    
    Parameters:
    vtk_path (str): Path to the directory containing the VTK file.
    filename (str): Name of the VTK file to process (default: "liver_tumor.vtk").
    """
    input_file = os.path.join(vtk_path, filename)
    polydata = read_vtk_file(input_file)

    # Apply connectivity filter
    connectivity_filter = vtk.vtkConnectivityFilter()
    connectivity_filter.SetInputData(polydata)
    connectivity_filter.SetExtractionModeToAllRegions()  # Extract all connected regions
    connectivity_filter.Update()

    num_regions = connectivity_filter.GetNumberOfExtractedRegions()
    print(f"Number of connected components found: {num_regions}")

    # Loop through each connected component and save it as a separate VTK file
    for i in tqdm(range(num_regions), desc="Saving connected components"):
        # Extract the specific region
        connectivity_filter.SetExtractionModeToSpecifiedRegions()
        connectivity_filter.InitializeSpecifiedRegionList()
        connectivity_filter.AddSpecifiedRegion(i)
        connectivity_filter.Update()

        # Write each connected component to a separate VTK file
        output_filename = os.path.join(vtk_path, f"livertumor_{i + 1:02}.vtk")
        save_vtk_file(connectivity_filter.GetOutput(), output_filename)

    print(f"Successfully saved {num_regions} connected components to {vtk_path}")

@timed_function

def nifti_to_vtk(nifti_file, vtk_path, args, structure_type, decimation_factor=1.0):
    """
    Convert NIfTI file to VTK files for each label (structure) within the segmentation.
    """
    os.makedirs(vtk_path, exist_ok=True)
    img = nib.load(nifti_file)
    data = img.get_fdata()
    label_map = {"liver_vessels": LABEL_MAP2, "total": LABEL_MAP, "body": LABEL_MAP3}.get(structure_type, {})
    smoothing_factors = {"venacava": 0.15, "skin": 0.8}
    
    def process_label(label):
        label_name = label_map.get(int(label), f"label_{int(label)}")
        vtk_img = create_vtk_image((data == label), args.spacing)
        mesh = create_mesh_with_marching_cubes(vtk_img)
        smoothed_mesh = smooth_mesh(mesh, relaxation_factor=smoothing_factors.get(label_name, 0.3))
        if label_name == "skin":
            smoothed_mesh = subdivide_mesh(smoothed_mesh, n=3)
        # Apply decimation for skin mesh
        if label_name == "skin" and decimation_factor < 1.0:
            smoothed_mesh = decimate_mesh(smoothed_mesh, 1.0 - decimation_factor)

        save_vtk_file(smoothed_mesh, os.path.join(vtk_path, f"{label_name}.vtk"))
        if label_name == "liver_tumor":
            split_connected_components(vtk_path, label_name)

    labels = [label for label in set(data.flatten()) if label != 0]
    
    with ThreadPoolExecutor() as executor:
        list(tqdm(executor.map(process_label, labels), total=len(labels), desc="Converting labels to VTK"))

def create_vtk_image(binary_mask, spacing):
    """Create a VTK image from a binary mask."""
    vtk_img = vtk.vtkImageData()
    vtk_img.SetDimensions(*binary_mask.shape)
    vtk_img.SetSpacing(spacing)
    vtk_data = numpy_support.numpy_to_vtk(binary_mask.ravel(order="F"), deep=True, array_type=vtk.VTK_FLOAT)
    vtk_img.GetPointData().SetScalars(vtk_data)
    return vtk_img

def read_vtk_file(file_path):
    """Read a VTK file and return the polydata."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"VTK file not found: {file_path}")
    
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(file_path)
    reader.Update()
    return reader.GetOutput()

def save_vtk_file(mesh, output_path):
    """Save a mesh as a VTK file."""
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output_path)
    writer.SetInputData(mesh)
    writer.Write()
