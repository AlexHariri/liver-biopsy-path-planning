import vtk
import os
import numpy as np
import time
from tqdm import tqdm
from vtk.util import numpy_support  # type: ignore
from preparation.utils import logging
from vtkmodules.vtkFiltersCore import vtkCellCenters
from concurrent.futures import ThreadPoolExecutor


# ----------------------------------------
# STRUCTURE DEFINITIONS
# ----------------------------------------

STRUCTURES = {
    "skin": {"keywords": ["skin"], "color": (1, 1, 1), "opacity": 0.5},
    "organs": {
        "keywords": [
            "kidney_left", "kidney_right", "kidneys", "lung_left", "lung_right",
            "leftlung", "rightlung", "uterus", "intestin", "liver_cyst", "gallbladder",
            "pancreas", "stomach", "colon", "heart", "hyperplasie", "stones",
            "biliary_system", "metal", "lymph_nodes", "surrenalgland_left",
            "surrenalgland_right", "bladder", "surrenalgland", "esophagus", "duodenum",
            "sigmoid", "spleen", "leftkidney", "rightkidney", "lung", "adrenal_gland_left",
            "adrenal_gland_right", "small_bowel", "kidney_cyst_left", "kidney_cyst_right",
        ],
        "color": (0.4, 0, 0),
        "opacity": 0,
    },
    "critical": {
        "keywords": [
            "portal_vein_and_splenic_vein", "artery", "venoussystem", "venacava",
            "aorta", "portalvein", "biliarysystem", "inferior_vena_cava", "pulmonary_vein",
            "iliac_vena_left", "iliac_vena_right", "brachiocephalic_vein",
            "brachiocephalic_trunk", "atrial_appendage", "superior_vena_cava",
            "thyroid_gland", "trachea",
        ],
        "color": (1, 0, 0),
        "opacity": 0,
    },
    "bones": {
        "keywords": [
            "bone", "rib", "vertebrae", "sternum", "spinal_cord", "autochthon", "hip",
            "scapula_left", "scapula_right", "costal_cartilages", "sacrum", "skull",
            "femur", "clavicula", "humerus",
        ],
        "color": (0.7,) * 3,
        "opacity": 0,
    },
    "muscles": {
        "keywords": ["iliopsoas", "gluteus_medius", "gluteus_minimus", "gluteus_maximus"],
        "color": (1, 0.4, 0.6),
        "opacity": 0,
    },
    "tumors": {
        "keywords": ["tumor", "liver_tumor", "leftsurre_tumor", "rightsurre_tumor", "metastasectomy", "metastasectomie"],
        "color": (0, 1, 1),
        "opacity":0,
    },
    "liver": {"keywords": ["liver"], "color": (0, 1, 0), "opacity": 0},
}

# ----------------------------------------
# SCENE AND ACTOR HANDLING
# ----------------------------------------

def process_vtk_files(folder_path, renderer, tumor_index):
    """
    Process VTK files in the given folder, apply properties to actors,
    and add them to the renderer. Returns collision_locators and key elements.
    """
    skin_actor = None
    center_of_tumor = ()
    structure_locators = {}

    for file_name in (f for f in os.listdir(folder_path) if f.endswith(".vtk")):
        file_path = os.path.join(folder_path, file_name)
        actor = create_vtk_actor(file_path)
        structure_properties = find_structure_type(file_name)
        lower_name = file_name.lower()

        if structure_properties:
            actor.GetProperty().SetColor(structure_properties["color"])
            actor.GetProperty().SetOpacity(structure_properties["opacity"])

            if "tumor" in lower_name:
                if str(tumor_index) not in lower_name and tumor_index != -1:
                    continue
                center_of_tumor = compute_actor_center(actor.GetBounds(), renderer)
            elif "skin" in lower_name:
                skin_actor = actor
            elif "liver" not in lower_name:
                # Build a locator for collision detection
                locator = vtk.vtkCellLocator()
                locator.SetDataSet(actor.GetMapper().GetInput())
                locator.BuildLocator()
                structure_locators[actor] = locator
        else:
            print(f"Unrecognized file: {file_name}")
            assign_random_color(actor)

        renderer.AddActor(actor)
        
    return structure_locators, structure_properties, skin_actor, center_of_tumor

def setup_rendering_scene(folder_path, args, log_file_name, new_log_entry):
    start = time.time()
    renderer, render_window, interactor = setup_vtk_renderer()
    collision_locators, structure_properties, skin, tumor = process_vtk_files(folder_path, renderer, args.tumorindex)
    logging(start, time.time(), "task-11", args=args if new_log_entry else None, log_file_name=log_file_name)
    return renderer, render_window, interactor, collision_locators, structure_properties, skin, tumor

# ----------------------------------------
# ACCESS AREA & COLLISION HANDLING
# ----------------------------------------

def find_accessible_area(skin, tumor, structure_properties, args, log_file_name):
    """
    Identify points within a specified proximity of the tumor,
    color them, and calculate their total area.
    """
    if not (skin and tumor):
        print("\n\tNo Skin or Tumor found\n\n")
        return None, None, None, None, None

    start = time.time()
    use_cells = args.polygons
    point_indices, total, center, coordinates = highlight_proximity_points(skin, tumor, structure_properties, args, use_cells=use_cells)
    area = calculate_area_of_points(coordinates)
    logging(start, time.time(), "task-12", amount_points_info=(len(point_indices), total), area=area, log_file_name=log_file_name)

    if point_indices.size == 0:
        print(f"\n\n\tNeedle Length too short: {args.length}\n\n")
        return None, None, None, None, None

    return point_indices, total, center, coordinates, area

def handle_collisions_if_needed(args, skin, tumor, collision_locators, point_indices, log_file_name):
    """
    Check for collision-free points and color them if necessary.
    """
    if args.nocollisions:
        return None, None
    start = time.time()
    use_cells = args.polygons
    count, coordinates = highlight_collision_free_points(skin, tumor, collision_locators, point_indices, args, use_cells=use_cells)
    area = calculate_area_of_points(coordinates)
    logging(start, time.time(), "task-13", amount_points_info=(count, len(point_indices)), area=area, log_file_name=log_file_name)
    return count, coordinates

def process_and_render_vtks(folder_path, args, new_log_entry=False, log_file_name="log"):
    renderer, render_window, interactor, collision_locators, structure_properties, skin, tumor = setup_rendering_scene(folder_path, args, log_file_name, new_log_entry)

    point_indices, total, center, coordinates, area = find_accessible_area(skin, tumor, structure_properties, args, log_file_name)

    if point_indices is None:
        return 0

    handle_collisions_if_needed(args, skin, tumor, collision_locators, point_indices, log_file_name)

    if not args.noscreenshots:
        distances = [400,500,600]
        for distance in distances:
            save_scene_screenshots(renderer, render_window, center, tumor, args, folder_path, camera_distance=distance)

    if args.visualize:
        renderer.SetBackground(0.1, 0.1, 0.1)
        render_window.Render()
        interactor.Start()

    return 1

# ----------------------------------------
# RENDERING & INTERACTION
# ----------------------------------------

def setup_vtk_renderer():
    """
    Set up a VTK rendering environment, including the renderer,
    render window, and interactor.
    """
    vtk.vtkObject.GlobalWarningDisplayOff()
    renderer = vtk.vtkRenderer()
    render_window = vtk.vtkRenderWindow()
    render_window.SetMultiSamples(0)
    render_window.AddRenderer(renderer)
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    return renderer, render_window, interactor

def create_vtk_actor(file_path):
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(file_path)
    reader.Update()

    poly_data = reader.GetOutput()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly_data)

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetMapper().ScalarVisibilityOff()
    return actor

# ----------------------------------------
# STRUCTURE PROPERTIES & TUMOR CENTER
# ----------------------------------------

def find_structure_type(file_name):
    lower_name = file_name.lower()
    for _, structure_properties in STRUCTURES.items():
        if any(keyword in lower_name for keyword in structure_properties["keywords"]):
            return structure_properties
    return None

def assign_random_color(actor):
    random_color = (
        vtk.vtkMath.Random(0, 0.7),
        vtk.vtkMath.Random(0, 0.7),
        vtk.vtkMath.Random(0, 0.7),
    )
    actor.GetProperty().SetColor(random_color)
    actor.GetProperty().SetOpacity(0.4)

def compute_actor_center(bounds, renderer=None):
    x = (bounds[0] + bounds[1]) / 2
    y = (bounds[2] + bounds[3]) / 2
    z = (bounds[4] + bounds[5]) / 2
    center = (x, y, z)
    if renderer:
        create_tumor_center(renderer, center)
    return center

def create_tumor_center(renderer, center_of_tumor, color=(0, 1, 1), radius=1.0):
    sphere_source = vtk.vtkSphereSource()
    sphere_source.SetCenter(center_of_tumor)
    sphere_source.SetRadius(radius)

    sphere_mapper = vtk.vtkPolyDataMapper()
    sphere_mapper.SetInputConnection(sphere_source.GetOutputPort())

    sphere_actor = vtk.vtkActor()
    sphere_actor.SetMapper(sphere_mapper)
    sphere_actor.GetProperty().SetColor(color)
    sphere_actor.GetProperty().SetOpacity(0.1)
    
    renderer.AddActor(sphere_actor)

# ----------------------------------------
# AREA & COLORING FUNCTIONS
# ----------------------------------------

def calculate_area_of_points(coordinates):
    """
    Calculate the surface area of a set of points using Delaunay triangulation.
    """
    points = vtk.vtkPoints()
    for c in coordinates:
        points.InsertNextPoint(c)

    poly_data = vtk.vtkPolyData()
    poly_data.SetPoints(points)

    delaunay = vtk.vtkDelaunay3D()
    delaunay.SetInputData(poly_data)
    delaunay.Update()

    geom = vtk.vtkGeometryFilter()
    geom.SetInputConnection(delaunay.GetOutputPort())
    geom.Update()

    mass = vtk.vtkMassProperties()
    mass.SetInputData(geom.GetOutput())
    area = mass.GetSurfaceArea()
    
    return round(area / 100, 2)

def extract_actor_data(actor, use_cells=False):
    actor_data = actor.GetMapper().GetInput()
    if use_cells:
        count = actor_data.GetNumberOfCells()
        centers = vtkCellCenters()
        centers.SetInputData(actor_data)
        centers.Update()
        arr = numpy_support.vtk_to_numpy(centers.GetOutput().GetPoints().GetData())
        scalars = actor_data.GetCellData().GetScalars()
    else:
        count = actor_data.GetNumberOfPoints()
        arr = np.array([actor_data.GetPoint(i) for i in range(count)])
        scalars = actor_data.GetPointData().GetScalars()

    if scalars is None:
        default = np.zeros((count, 3), dtype=np.uint8)
        arr_vtk = numpy_support.numpy_to_vtk(default, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        if use_cells:
            actor_data.GetCellData().SetScalars(arr_vtk)
            scalars = actor_data.GetCellData().GetScalars()
        else:
            actor_data.GetPointData().SetScalars(arr_vtk)
            scalars = actor_data.GetPointData().GetScalars()
        actor_data.Modified()

    return actor_data, arr, numpy_support.vtk_to_numpy(scalars), count

def apply_colors(structure, colors, actor, use_cells=False):
    arr = numpy_support.numpy_to_vtk(colors, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    if use_cells:
        structure.GetCellData().SetScalars(arr)
    else:
        structure.GetPointData().SetScalars(arr)
    structure.Modified()
    actor.GetMapper().ScalarVisibilityOn()

def highlight_proximity_points(actor, target_center, structure_properties, args, use_cells=False):
    actor_data, positions, _, count = extract_actor_data(actor, use_cells)
    colors = np.zeros((count, 3), dtype=np.uint8)
    limit = args.length**2
    target = np.array(target_center)

    chunk_size = max(1, count // 100)  # Define a chunk size for progress
    point_indices = []
    coordinates = []

    with tqdm(total=count, desc="COLORING ACCESS AREA", unit="points") as pbar:
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            chunk_positions = positions[start:end]
            distances = np.sum((chunk_positions - target)**2, axis=1)
            mask = distances <= limit
            colors[start:end][mask] = [0, 50, 255]
            colors[start:end][~mask] = structure_properties["color"]
            point_indices.extend(np.where(mask)[0] + start)
            coordinates.extend(chunk_positions[mask])
            pbar.update(end - start)  # Update progress

    # Convert results to arrays
    point_indices = np.array(point_indices)
    coordinates = np.array(coordinates)

    # Calculate the closest center
    center = coordinates[np.argmin(np.linalg.norm(coordinates - target, axis=1))] if coordinates.size > 0 else (0, 0, 0)

    apply_colors(actor_data, colors, actor, use_cells)
    return point_indices, count, center, coordinates

def highlight_collision_free_points(actor, target_center, collision_locators, point_indices, args, use_cells=False):
    """
    Optimized function to color collision-free elements sequentially.
    """
    actor_data, positions, scalars, _ = extract_actor_data(actor, use_cells)
    coordinates = []

    with tqdm(total=len(point_indices), desc="CALCULATING COLLISIONS", unit="collision") as pbar:
        for index in point_indices:
            if not check_collision(positions[index], target_center, collision_locators, args):
                scalars[index] = [255, 255, 0]  # Mark as collision-free
                coordinates.append(positions[index])  # Add position if collision-free
            pbar.update(1)  # Update progress

    apply_colors(actor_data, scalars, actor, use_cells)
    return len(coordinates), coordinates

def highlight_collision_free_points_threadpool(actor, target_center, collision_locators, point_indices, args, use_cells=False):
    """
    Optimized function to color collision-free elements in parallel.
    """
    actor_data, positions, scalars, _ = extract_actor_data(actor, use_cells)

    def check_collision_idx(index):
        if not check_collision(positions[index], target_center, collision_locators, args):
            scalars[index] = [255, 255, 0]  # Mark as collision-free
            return positions[index]
        return None

    with tqdm(total=len(point_indices), desc="CALCULATING COLLISIONS", unit="collision") as pbar:
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(check_collision_idx, point_indices))
            pbar.update(len(point_indices))  # Batch update progress

    coordinates = [r for r in results if r is not None]
    apply_colors(actor_data, scalars, actor, use_cells)
    return len(coordinates), coordinates


# ----------------------------------------
# COLLISION & GEOMETRIC CHECKS
# ----------------------------------------

def check_collision(skin_point, target_center, structure_locators, args):
    for locator in structure_locators.values():
        if check_line_intersection_obb(skin_point, target_center, locator, args.diameter):
            return True
    return False

def check_line_intersection_obb(start_point, end_point, structure_locator, proximity_threshold):
    start_vtk_point = [float(coord) for coord in start_point]
    end_vtk_point = [float(coord) for coord in end_point]

    t = vtk.reference(0.0)
    x = [0.0, 0.0, 0.0]
    pcoords = [0.0, 0.0, 0.0]
    subId = vtk.reference(0)
    intersected = structure_locator.IntersectWithLine(
        start_vtk_point, end_vtk_point, proximity_threshold, t, x, pcoords, subId
    )
    return intersected > 0

def check_line_intersection(start_point, end_point, structure_locator, proximity_threshold):
    implicit_distance = vtk.vtkImplicitPolyDataDistance()
    implicit_distance.SetInput(structure_locator.GetDataSet())

    num_samples = 50
    line_vec = np.array(end_point) - np.array(start_point)
    for i in range(num_samples + 1):
        t = i / num_samples
        point = np.array(start_point) + t * line_vec
        distance = implicit_distance.EvaluateFunction(point)
        if abs(distance) < proximity_threshold:
            return True
    return False

# ----------------------------------------
# SCREENSHOT & CAMERA FUNCTIONS
# ----------------------------------------

def calculate_camera_position(direction_vector, center_of_tumor, distance, rotation_angle=0):
    if rotation_angle != 0:
        angle_rad = np.radians(rotation_angle)
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad),  np.cos(angle_rad), 0],
            [0, 0, 1],
        ])
        rotated_vector = np.dot(rotation_matrix, direction_vector)
    else:
        rotated_vector = direction_vector
    return np.array(center_of_tumor) - rotated_vector * distance

def render_and_save(renderer, render_window, camera_position, focal_point, output_path):
    """
    Render a scene off-screen and save it to a file.
    """
    # Configure the camera
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*focal_point)
    camera.SetPosition(*camera_position)
    camera.SetViewUp(0, 0, 1)

    # Enable off-screen rendering
    render_window.SetOffScreenRendering(1)
    render_window.Render()

    # Capture the rendered image
    window_to_image_filter = vtk.vtkWindowToImageFilter()
    window_to_image_filter.SetInput(render_window)
    window_to_image_filter.Update()

    # Save the image to a file
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(output_path)
    writer.SetInputConnection(window_to_image_filter.GetOutputPort())
    writer.Write()

def generate_image_path(view, args, camera_distance, base_dir="./images"):
    """
    Generate the file path for saving an image based on scan, tumor, view, and parameters.
    """
    folder = os.path.join(base_dir, f"scan_{args.image}", f"tumor_{args.tumorindex}")
    os.makedirs(folder, exist_ok=True)
    filename = f"len{args.length}_dia{args.diameter}_dist{camera_distance}_view{view}.png"
    return os.path.join(folder, filename)

def save_scene_screenshots(renderer, render_window, access_area_center, center_of_tumor, args, folder_path="./images/", camera_distance=600):
    """
    Save multiple camera views of the rendered scene with different rotations.
    """
    # Configuration
    rotation_angles = [-40, -20, 0, 20, 40]  # Head-on, left, right, wider left, wider right
    resolution = (2000, 2000)

    # Prepare render window
    render_window.SetSize(*resolution)
    os.makedirs(folder_path, exist_ok=True)

    # Calculate direction vector
    direction_vector = np.array(center_of_tumor) - np.array(access_area_center)
    direction_vector[2] = 0
    direction_vector /= np.linalg.norm(direction_vector)

    # Generate camera positions and save screenshots
    for idx, angle in enumerate(rotation_angles, start=1):
        output_path = generate_image_path(idx, args, camera_distance)
        camera_position = calculate_camera_position(direction_vector, center_of_tumor, camera_distance, angle)
        render_and_save(renderer, render_window, camera_position, center_of_tumor, output_path)

    print(f"\n\nSCREENSHOTS SAVED: {folder_path}\n")
