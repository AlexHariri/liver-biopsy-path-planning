import vtk
import os
from tqdm import tqdm
import numpy as np
import argparse

""" 
VISUALIZE SCRIPT 2
presegmented ct scans into vtk files using ircad: https://www.ircad.fr/research/data-sets/liver-segmentation-3d-ircadb-01/ 
- mesh rendering of structures
- checks every point in structure for collision with trajectory
"""


# Define structures by their visual properties
STRUCTURES = {
    "skin": {
        "keywords": ["skin"],
        "color": (0.1, 0.1, 0.1),  # Light Skin Color
        "opacity": 0.6,
    },
    "organs": {
        "keywords": [
            "kidney_left",
            "kidney_right",
            "kidneys",
            "lung_left",
            "lung_right",
            "leftlung",
            "rightlung",
            "uterus",
            "intestin",
            "liver_cyst",
            "gallbladder",
            "pancreas",
            "stomach",
            "colon",
            "heart",
            "hyperplasie",
            "stones",
            "biliary_system",
            "metal",
            "lymph_nodes",
            "surrenalgland_left",
            "surrenalgland_right",
            "bladder",
            "surrenalgland",
            "esophagus",
            "duodenum",
            "sigmoid",
            "spleen",
            "leftkidney",
            "rightkidney",
            "lung",
        ],
        "color": (0.0, 0.0, 0.0),  # Black
        "opacity": 0.3,
    },
    "critical": {
        "keywords": [
            "portal_vein_and_splenic_vein",
            "artery",
            "venoussystem",
            "venacava",
            "aorta",
            "portalvein",
            "biliarysystem",
        ],
        "color": (1, 0, 0),  # Red
        "opacity": 1,
    },
    "bones": {
        "keywords": ["bone"],
        "color": (1.0, 1.0, 0.7),  # white
        "opacity": 1,
    },
    "tumors": {
        "keywords": [
            "tumor",
            "liver_tumor",
            "leftsurre_tumor",
            "rightsurre_tumor",
            "metastasectomy",
            "metastasectomie",
        ],
        "color": (0, 1, 1),  # Cyan
        "opacity": 0.6,
    },
    "liver": {
        "keywords": ["liver"],
        "color": (0, 1, 0),  # Green
        "opacity": 0.1,
    },
}


# ARGUMENT PARSING
def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualization script with optional parameters"
    )
    parser.add_argument(
        "-s", "--samples", type=int, default=1, help="Number of samples for skin points"
    )
    parser.add_argument(
        "-d",
        "--diameter",
        type=float,
        default=5,
        help="Diameter of the needle for proximity threshold",
    )
    parser.add_argument(
        "-l",
        "--length",
        type=float,
        default=100.0,
        help="Length of the needle for threshold distance",
    )
    parser.add_argument(
        "-vo",
        "--visualizeonly",
        action="store_true",
        help="Visualize only and skip calculating collisions",
    )
    return parser.parse_args()


# VTK
def visualize_vtk_files(
    folder_path, skin_samples, proximity_threshold, threshold_distance, visualize_only
):
    """Visualizes VTK files in the specified folder with appropriate color and opacity settings."""
    renderer, render_window, interactor = setup_vtk_renderer()
    tumor_center = None
    structures_actors = []
    skin_actor = None
    structure_locators = {}

    for file_name in filter(lambda f: f.endswith(".vtk"), os.listdir(folder_path)):
        file_path = os.path.join(folder_path, file_name)

        actor = create_vtk_actor(file_path)
        structure_properties = find_structure_type(file_name)

        if structure_properties:
            apply_properties(actor, structure_properties)

            if "tumor" in file_name.lower():
                tumor_center = calculate_target_center(actor, renderer)
            elif "skin" in file_name.lower():
                skin_actor = actor
            elif "liver" in file_name.lower():
                print("liver")
            else:
                structures_actors.append(actor)

                # Create and store locator for each structure for collision detection
                locator = vtk.vtkOBBTree()
                locator.SetDataSet(actor.GetMapper().GetInput())
                locator.BuildLocator()
                structure_locators[actor] = locator

        else:
            apply_random_color(actor)

        renderer.AddActor(actor)

    # Apply coloring based on collision checks
    if skin_actor and tumor_center:
        # First, color points within proximity to the tumor center
        color_points_within_proximity(
            skin_actor, tumor_center, threshold_distance=threshold_distance
        )

    # Then, if visualize_only is False, check for collision-free points and update colors
    if not visualize_only:
        color_collision_free_points(
            skin_actor,
            tumor_center,
            structures_actors,
            structure_locators,
            samples=skin_samples,
            proximity_threshold=proximity_threshold,
        )

    start_vtk_rendering(render_window, interactor, renderer)


def setup_vtk_renderer():
    """Sets up VTK renderer, window, and interactor."""
    renderer = vtk.vtkRenderer()
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    return renderer, render_window, interactor


def create_vtk_actor(file_path):
    """Creates a VTK actor for the given file path."""
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(file_path)
    reader.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(reader.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    return actor


def start_vtk_rendering(render_window, interactor, renderer):
    """Starts the VTK rendering process."""
    renderer.SetBackground(0.1, 0.1, 0.1)
    render_window.Render()
    interactor.Start()


# HANDLING STRUCTURE PROPERTIES
def find_structure_type(file_name):
    """Determines the type of structure based on the file name."""
    lower_name = file_name.lower()
    for struct_type, properties in STRUCTURES.items():
        if any(keyword in lower_name for keyword in properties["keywords"]):
            return properties
    return None


def set_actor_properties(actor, color, opacity):
    """Sets color and opacity for an actor."""
    actor.GetProperty().SetColor(color)
    actor.GetProperty().SetOpacity(opacity)


def apply_properties(actor, properties):
    """Applies color and opacity properties to a VTK actor."""
    color = properties["color"]
    opacity = properties["opacity"]
    set_actor_properties(actor, color, opacity)


def apply_random_color(actor):
    """Applies a random color to a VTK actor."""
    random_color = (
        vtk.vtkMath.Random(1, 1),
        vtk.vtkMath.Random(1, 1),
        vtk.vtkMath.Random(1, 1),
    )
    actor.GetProperty().SetColor(random_color)
    actor.GetProperty().SetOpacity(0.1)


# TUMOR
def calculate_target_center(actor, renderer):
    """Calculates the center of the target structure represented by the actor."""
    polydata = actor.GetMapper().GetInput()
    points = polydata.GetPoints()

    center = [0.0, 0.0, 0.0]
    num_points = points.GetNumberOfPoints()

    for i in range(num_points):
        point = points.GetPoint(i)
        center[0] += point[0]
        center[1] += point[1]
        center[2] += point[2]

    # Calculate the average to get the centroid
    center[0] /= num_points
    center[1] /= num_points
    center[2] /= num_points

    create_tumor_center(renderer, tuple(center))

    return tuple(center)


def create_tumor_center(renderer, tumor_center, color=(1, 1, 1), radius=3.0):
    """Creates a small colored sphere at the tumor center location."""
    # Create a sphere source at the tumor center location
    sphere_source = vtk.vtkSphereSource()
    sphere_source.SetCenter(tumor_center)
    sphere_source.SetRadius(radius)

    # Create a mapper and actor for the sphere
    sphere_mapper = vtk.vtkPolyDataMapper()
    sphere_mapper.SetInputConnection(sphere_source.GetOutputPort())

    sphere_actor = vtk.vtkActor()
    sphere_actor.SetMapper(sphere_mapper)

    # Set the color of the tumor center
    sphere_actor.GetProperty().SetColor(color)

    # Add the actor to the renderer to visualize the colored tumor center
    renderer.AddActor(sphere_actor)


# COLORING SKIN POINTS
def color_collision_free_points(
    skin_actor,
    target_center,
    structures_actors,
    structure_locators,
    samples,
    proximity_threshold,
):
    """Colors sampled yellow points blue if they have a clear path to the target center."""
    skin_polydata = skin_actor.GetMapper().GetInput()
    skin_points = skin_polydata.GetPoints()
    initial_colors = skin_polydata.GetPointData().GetArray(
        "InitialColors"
    )  # Access initial colors array
    final_colors = vtk.vtkUnsignedCharArray()
    final_colors.SetNumberOfComponents(3)
    final_colors.SetName("FinalColors")

    total_points = skin_points.GetNumberOfPoints()

    # Initialize final colors to match initial colors
    for i in range(total_points):
        initial_color = initial_colors.GetTuple3(i)
        final_colors.InsertNextTuple3(*initial_color)

    with tqdm(
        total=total_points // samples, desc="Checking collisions", unit="point"
    ) as pbar:
        for i in range(0, total_points, samples):  # using sample size as step size
            current_color = initial_colors.GetTuple3(i)

            if current_color == (255.0, 255.0, 0.0):  # Only check yellow points
                skin_point = skin_points.GetPoint(i)
                has_collision = check_collision(
                    skin_point,
                    target_center,
                    structures_actors,
                    structure_locators,
                    proximity_threshold,
                )

                if not has_collision:
                    final_colors.SetTuple3(
                        i, 0, 0, 255
                    )  # Blue for points without collisions

            pbar.update(1)

    skin_polydata.GetPointData().SetScalars(final_colors)  # Display final colors
    skin_polydata.Modified()
    skin_actor.GetMapper().ScalarVisibilityOn()


def color_points_within_proximity(skin_actor, target_center, threshold_distance):
    """Colors skin points yellow if within threshold distance to target center, otherwise gray."""
    skin_polydata = skin_actor.GetMapper().GetInput()
    skin_points = skin_polydata.GetPoints()
    initial_colors = vtk.vtkUnsignedCharArray()
    initial_colors.SetNumberOfComponents(3)
    initial_colors.SetName("InitialColors")

    total_points = skin_points.GetNumberOfPoints()

    # Initialize colors based on proximity
    for i in range(total_points):
        skin_point = skin_points.GetPoint(i)
        distance = vtk.vtkMath.Distance2BetweenPoints(skin_point, target_center)

        if distance < threshold_distance**2:
            initial_colors.InsertNextTuple3(255, 255, 0)  # Yellow
        else:
            initial_colors.InsertNextTuple3(240, 240, 240)  # Gray

    skin_polydata.GetPointData().AddArray(initial_colors)  # Store initial colors
    skin_polydata.GetPointData().SetScalars(initial_colors)  # Display initial colors


# COLLISION DETECTION
def check_collision(
    skin_point,
    target_center,
    structures_actors,
    structure_locators,
    proximity_threshold,
):
    sampling = True
    for structure_actor in structures_actors:
        if does_line_proximity_structure(
            skin_point, target_center, structure_actor, proximity_threshold
        ):
            return True
    return False


def point_to_line_distance(point, line_start, line_end):
    """Calculates the shortest distance from a point to a line segment."""
    # Convert input points to numpy arrays for vector calculations
    line_vec = np.array(line_end) - np.array(line_start)
    point_vec = np.array(point) - np.array(line_start)
    line_len = np.linalg.norm(line_vec)

    # Handle the case where line_start and line_end are the same point
    if line_len == 0:
        return float(
            np.linalg.norm(point_vec)
        )  # Distance from point to line_start as a float

    # Calculate the closest point on the line segment to 'point'
    line_unitvec = line_vec / line_len
    projection = np.dot(point_vec, line_unitvec)
    if projection < 0:
        closest_point = line_start
    elif projection > line_len:
        closest_point = line_end
    else:
        closest_point = line_start + projection * line_unitvec

    # Return the Euclidean distance from the point to the closest point on the line as a float
    return float(np.linalg.norm(np.array(point) - closest_point))


def does_line_proximity_structure(
    start_point, end_point, structure_actor, proximity_threshold
):
    """Checks if any point on the structure is within proximity_threshold of the line segment."""
    polydata = structure_actor.GetMapper().GetInput()
    points = polydata.GetPoints()

    for i in range(points.GetNumberOfPoints()):
        structure_point = points.GetPoint(i)

        # Calculate distance and ensure it is a float
        distance = point_to_line_distance(structure_point, start_point, end_point)

        if distance < proximity_threshold:
            return True  # Proximity collision detected

    return False  # No proximity collision detected


# MAIN EXECUTION
if __name__ == "__main__":
    args = parse_args()  # Parse command-line arguments
    scan = "1.2"
    database = "3Dircadb"
    folder_path = f"D:\\segmentations\\{database}\\{database}{scan}\\MESHES_VTK"
    visualize_vtk_files(
        folder_path,
        skin_samples=args.samples,
        proximity_threshold=args.diameter,
        threshold_distance=args.length,
        visualize_only=args.visualizeonly,
    )
