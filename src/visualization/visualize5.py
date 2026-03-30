import vtk
import os
import numpy as np
import time
from tqdm import tqdm
from vtk.util import numpy_support  # type: ignore
from preparation.utils import logging
from vtkmodules.vtkFiltersCore import vtkCellCenters
from concurrent.futures import ThreadPoolExecutor

import tempfile

from visualization.write_mitk_scene import write_mitk_scene
from vtk.util.numpy_support import vtk_to_numpy

class VTKProcessor:
    
    # ----------------------------------------
    # Initialization and Setup
    # ----------------------------------------

    def __init__(self, args):
        self.args = args
        self.collision_method = self.check_line_intersection_obb  # Default collision method
        self.structures = {
    "skin": {"keywords": ["skin"], "color": (0,0,0), "opacity": 0.4},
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
        "color": (0.5, 0, 0),
        "opacity": 1,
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
        "opacity": 1,
    },
    "bones": {
        "keywords": [
            "bone", "rib", "vertebrae", "sternum", "spinal_cord", "autochthon", "hip",
            "scapula_left", "scapula_right", "costal_cartilages", "sacrum", "skull",
            "femur", "clavicula", "humerus",
        ],
        "color": (0.8,) * 3,
        "opacity": 1,
    },
    "muscles": {
        "keywords": ["iliopsoas", "gluteus_medius", "gluteus_minimus", "gluteus_maximus"],
        "color": (1, 0.4, 0.6),
        "opacity": 1,
    },
    "tumors": {
        "keywords": ["tumor", "liver_tumor", "leftsurre_tumor", "rightsurre_tumor", "metastasectomy", "metastasectomie"],
        "color": (0, 1, 1),
        "opacity": 1,
    },
    "liver": {"keywords": ["liver"], "color": (0, 1, 0), "opacity": 0.15},
}
        self.args.tumorindex = getattr(args, 'tumorindex', 1)
        self.args.polygons = getattr(args, 'polygons', False)
        self.args.noscreenshots = getattr(args, 'noscreenshots', False)
        self.args.visualize = getattr(args, 'visualize', False)
        self.args.length = getattr(args, 'length', 100)
        self.args.diameter = getattr(args, 'diameter', 1.0)

    @staticmethod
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

    @staticmethod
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
    # Structure and Properties Management
    # ----------------------------------------

    def find_structure_type(self, file_name):
        lower_name = file_name.lower()
        for _, structure_properties in self.structures.items():
            if any(keyword in lower_name for keyword in structure_properties["keywords"]):
                return structure_properties
        return None

    @staticmethod
    def assign_random_color(actor):
        random_color = (
            vtk.vtkMath.Random(0, 0.7),
            vtk.vtkMath.Random(0, 0.7),
            vtk.vtkMath.Random(0, 0.7),
        )
        actor.GetProperty().SetColor(random_color)
        actor.GetProperty().SetOpacity(0.4)


    # ----------------------------------------
    # Processing and Rendering
    # ----------------------------------------

    def process_vtk_files(self, folder_path, renderer):
        self.folder_path = folder_path

        skin_actor = None
        center_of_tumor = ()
        structure_locators = {}

        for file_name in (f for f in os.listdir(folder_path) if f.endswith(".vtk")):
            file_path = os.path.join(folder_path, file_name)
            actor = self.create_vtk_actor(file_path)
            actor.mitk_user_data = file_name
            structure_properties = self.find_structure_type(file_name)
            lower_name = file_name.lower()

            if structure_properties:
                actor.GetProperty().SetColor(structure_properties["color"])
                actor.GetProperty().SetOpacity(structure_properties["opacity"])
                #actor.GetProperty().SetRepresentationToWireframe() # enables wirframe presentation

                if "tumor" in lower_name:
                    if self.args.tumorindex is not None:
                        if str(self.args.tumorindex) not in lower_name and self.args.tumorindex != -1:
                            continue
                        center_of_tumor = self.compute_actor_center(actor.GetBounds(), renderer)
                elif "skin" in lower_name:
                    skin_actor = actor
                elif "liver" not in lower_name:
                    locator = vtk.vtkCellLocator()
                    locator.SetDataSet(actor.GetMapper().GetInput())
                    locator.BuildLocator()
                    structure_locators[actor] = locator
            else:
                print(f"Unrecognized file: {file_name}")
                self.assign_random_color(actor)

            renderer.AddActor(actor)

        if self.args.targetpoint is not None:
            center_of_tumor = self.args.targetpoint
            if renderer:
                self.create_tumor_center(renderer, center_of_tumor)
        return structure_locators, structure_properties, skin_actor, center_of_tumor

    def setup_rendering_scene(self, folder_path, log_file_name, new_log_entry):
        self.folder_path = folder_path

        start = time.time()
        renderer, render_window, interactor = self.setup_vtk_renderer()
        collision_locators, structure_properties, skin, tumor = self.process_vtk_files(folder_path, renderer)
        logging(
            start,
            time.time(),
            "task-11",
            args=self.args if new_log_entry else None,
            log_file_name=log_file_name,
        )
        return renderer, render_window, interactor, collision_locators, structure_properties, skin, tumor

    def process_and_render_vtks(self, folder_path, new_log_entry=False, log_file_name="log"):
        self.folder_path = folder_path
        renderer, render_window, interactor, collision_locators, structure_properties, skin, tumor = self.setup_rendering_scene(
            folder_path, log_file_name, new_log_entry
        )

        point_indices, total, center, coordinates, area = self.find_accessible_area(
            skin, tumor, structure_properties, log_file_name
        )

        if point_indices is None:
            return 0

        self.handle_collisions_if_needed(skin, tumor, collision_locators, point_indices, log_file_name)

        print(f"Writing colored skin to {folder_path+'/skin_colored.vtp'} ...", end="")
        skinPolyData = skin.GetMapper().GetInput()
        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(folder_path+'/skin_colored.vtp')
        writer.SetInputData(skinPolyData)
        writer.Write()
        print("done.")

        if not self.args.noscreenshots:
            distances = [400]
            for distance in distances:
                self.save_scene_screenshots(renderer, render_window, center, tumor, folder_path, camera_distance=distance)

        if self.args.write_x3d:
            print(f"Writing x3d scene to {folder_path+'/scene.x3d'} ... ", end="")
            writer = vtk.vtkX3DExporter()
            writer.SetRenderWindow(render_window)
            writer.SetFileName(folder_path+"/scene.x3d")
            writer.Write()
            print("done.")

        if self.args.write_mitkscene:
            print(f"Writing mitkscene to {folder_path+'/mitkscene.mitk'} ... ", end="")
            with tempfile.TemporaryDirectory() as tmp_dir:
                write_mitk_scene(folder_path+"/mitkscene.mitk", render_window, tmp_dir=tmp_dir)
            print("done.")

        if self.args.visualize:
            renderer.SetBackground(0.1, 0.1, 0.1)
            render_window.Render()
            interactor.Start()

        return 1

    def find_accessible_area(self, skin, tumor, structure_properties, log_file_name):
        if not (skin and tumor):
            print("\n\tNo Skin or Tumor found\n\n")
            return None, None, None, None, None

        start = time.time()
        use_cells = self.args.polygons
        point_indices, total, center, coordinates = self.clip_to_proximity_points(
            skin, tumor, structure_properties, use_cells=use_cells
        )
        logging(
            start,
            time.time(),
            "task-12",
            amount_points_info=(len(point_indices), total),
            log_file_name=log_file_name,
        )

        start = time.time()
        area = self.calculate_area_of_collisions(skin, self.args.length, True)
        logging(
            start,
            time.time(),
            "task-12b",
            amount_points_info=(len(point_indices), total),
            area=area,
            log_file_name=log_file_name,
        )

        if point_indices.size == 0:
            print(f"\n\n\tNeedle Length too short: {self.args.length}\n\n")
            return None, None, None, None, None

        return point_indices, total, center, coordinates, area

    def handle_collisions_if_needed(self, skin, tumor, collision_locators, point_indices, log_file_name):
        if self.args.nocollisions:
            return None, None

        start = time.time()
        use_cells = self.args.polygons
        count, coordinates = self.highlight_collision_free_points(
            skin, tumor, collision_locators, point_indices, use_cells=use_cells
        )
        logging(
            start,
            time.time(),
            "task-13",
            amount_points_info=(count, len(point_indices)),
            log_file_name=log_file_name,
        )

        start = time.time()
        area = self.calculate_area_of_collisions(skin, self.args.diameter, False)
        logging(
            start,
            time.time(),
            "task-13b",
            amount_points_info=(count, len(point_indices)),
            area=area,
            log_file_name=log_file_name,
        )

        return count, coordinates
    def _jaccard(self, a: set[int], b: set[int]) -> float:
        if not a and not b:
            return 1.0
        return len(a & b) / max(1, len(a | b))

    def _run_collision_method(
        self,
        method_name: str,
        skin,
        tumor_center,
        collision_locators,
        point_indices,
        use_cells: bool = False,
        warmup: int = 200,
        repeats: int = 1,
    ):
        """
        Runs collision detection using chosen method on EXACT SAME inputs.
        Returns: (best_time_s, good_set, good_count)
        """
        self.set_collision_method(method_name)
        actor_data, positions, scalars, _ = self.extract_actor_data(skin, use_cells)

        # Warmup (stabilisiert Cache/VTK intern)
        for k in range(min(warmup, len(point_indices))):
            idx = int(point_indices[k])
            _ = self.check_collision(positions[idx], tumor_center, collision_locators)

        best_t = float("inf")
        best_good = set()

        for _rep in range(repeats):
            good = set()
            t0 = time.perf_counter()

            for idx in point_indices:
                idx = int(idx)
                collision, _dist = self.check_collision(positions[idx], tumor_center, collision_locators)
                if not collision:
                    good.add(idx)

            dt = time.perf_counter() - t0
            if dt < best_t:
                best_t = dt
                best_good = good

        return best_t, best_good, len(best_good)

    def benchmark_collision_methods(
        self,
        folder_path,
        methods=("obb", "numpy"),
        warmup=200,
        repeats=1,
        log_file_name="benchmark",
    ):
        """
        Build scene ONCE, compute point_indices ONCE, then benchmark each method fairly.
        """
        renderer, render_window, interactor, collision_locators, structure_properties, skin, tumor = self.setup_rendering_scene(
            folder_path, log_file_name, new_log_entry=False
        )

        use_cells = self.args.polygons
        point_indices, total, center, coordinates, area = self.find_accessible_area(
            skin, tumor, structure_properties, log_file_name
        )
        if point_indices is None:
            return 0

        print(f"\n[BENCH] scan={self.args.image} tumor={self.args.tumorindex} points={len(point_indices)} locators={len(collision_locators)}")

        results = {}
        for m in methods:
            dt, good_set, good_count = self._run_collision_method(
                m, skin, tumor, collision_locators, point_indices,
                use_cells=use_cells, warmup=warmup, repeats=repeats
            )
            results[m] = (dt, good_set, good_count)
            print(f"{m}: loop={dt:.3f}s good={good_count}")

        if len(methods) >= 2:
            m1, m2 = methods[0], methods[1]
            t1, s1, c1 = results[m1]
            t2, s2, c2 = results[m2]

            speedup = (t2 / t1) if t1 > 0 else float("inf")
            jac = self._jaccard(s1, s2)
            diff = c2 - c1

            print(f"speedup {m1} vs {m2}: {speedup:.2f}x")
            print(f"jaccard(good sets)={jac:.2f}")
            print(f"diff good: {diff:+d}")

        return 1
    # ----------------------------------------
    #  Geometry and Collision Checks
    # ----------------------------------------

    def compute_actor_center(self, bounds, renderer=None):
        x = (bounds[0] + bounds[1]) / 2
        y = (bounds[2] + bounds[3]) / 2
        z = (bounds[4] + bounds[5]) / 2
        center = (x, y, z)
        if renderer:
            self.create_tumor_center(renderer, center)
        return center

    def set_collision_method(self, method_name):
        """
        Dynamically set the collision method.
        """
        if method_name == "obb":
            self.collision_method = self.check_line_intersection_obb
        elif method_name == "classic":
            self.collision_method = self.check_line_intersection
        elif method_name == "numpy":
            self.collision_method = self.check_line_intersection_numpy
        else:
            raise ValueError(f"Unknown collision method: {method_name}")

    def check_collision(self, skin_point, target_center, structure_locators):
        """
        Use the configured collision method to perform the check.
        """
        collision = False
        min_distance = 10000.
        for locator in structure_locators.values():
            cur_collision, dist = self.collision_method(skin_point, target_center, locator, self.args.diameter*2)
            if cur_collision:
                if dist is not None:
                    if not collision:
                        min_distance = dist
                    else:
                        min_distance = min(dist, min_distance)
                collision = True
                if min_distance < self.args.diameter:
                    return collision, min_distance # FASTER, BUT A BIT LESS ACCURATE!
        return collision, min_distance

    def check_line_intersection_obb(self, start_point, end_point, structure_locator, proximity_threshold):
        start_vtk_point = [float(coord) for coord in start_point]
        end_vtk_point = [float(coord) for coord in end_point]

        t = vtk.reference(0.0)
        x = [0.0, 0.0, 0.0]
        pcoords = [0.0, 0.0, 0.0]
        subId = vtk.reference(0)
        intersected = structure_locator.IntersectWithLine(
            start_vtk_point, end_vtk_point, proximity_threshold, t, x, pcoords, subId
        )
        if intersected > 0:
            return True, 0
        return False, proximity_threshold*2

    def check_line_intersection(self, start_point, end_point, structure_locator, proximity_threshold):
        implicit_distance = vtk.vtkImplicitPolyDataDistance()
        implicit_distance.SetInput(structure_locator.GetDataSet())

        num_samples = 50
        line_vec = np.array(end_point) - np.array(start_point)
        for i in range(num_samples + 1):
            t = i / num_samples
            point = np.array(start_point) + t * line_vec
            distance = implicit_distance.EvaluateFunction(point)
            if abs(distance) < proximity_threshold:
                return True, abs(distance)
        return False, abs(distance)

    def polydata_min_distance_segment_vectorized(polydata, A, B):
        pts = vtk_to_numpy(polydata.GetPoints().GetData())
        AB = B - A
        AB_norm_sq = np.dot(AB, AB)
        AP = pts - A


        # Project each point onto the line segment
        t = np.dot(AP, AB) / AB_norm_sq  # shape: (num_points,)

        # Clamp t to [0, 1] for segment
        t_clamped = np.clip(t, 0.0, 1.0)

        # Closest point on segment for each point in pts
        closest = A + np.outer(t_clamped, AB)

        # Compute distances from pts to their closest point on segment
        dists = np.linalg.norm(pts - closest, axis=1)

        return np.min(dists)

    def pts_distance_segment_vectorized(pts, A, B):
        AB = B - A
        AB_norm_sq = np.dot(AB, AB)
        AP = pts - A


        # Project each point onto the line segment
        t = np.dot(AP, AB) / AB_norm_sq  # shape: (num_points,)

        # Clamp t to [0, 1] for segment
        t_clamped = np.clip(t, 0.0, 1.0)

        # Closest point on segment for each point in pts
        closest = A + np.outer(t_clamped, AB)

        # Compute distances from pts to their closest point on segment
        dists = np.linalg.norm(pts - closest, axis=1)

        return np.min(dists)

    def check_line_intersection_numpy(self, start_point, end_point, structure_locator, proximity_threshold):
        start_vtk_point = np.array([float(coord) for coord in start_point])
        end_vtk_point = np.array([float(coord) for coord in end_point])

        t = vtk.reference(0.0)
        x = [0.0, 0.0, 0.0]
        pcoords = [0.0, 0.0, 0.0]
        subId = vtk.reference(0)
        cellId = vtk.reference(0)
        intersected = structure_locator.IntersectWithLine(
            start_vtk_point, end_vtk_point, proximity_threshold, t, x, pcoords, subId, cellId
        )

        if intersected > 0:
            polydata = structure_locator.GetDataSet()
            # pts_vtk = polydata.GetCell(cellId).GetPoints().GetData()   # vtkDataArray of coordinates
            # pts_np = vtk_to_numpy(pts_vtk).reshape(-1, 3)

            # dist= VTKProcessor.pts_distance_segment_vectorized(pts_np, start_vtk_point, end_vtk_point)
            distance = VTKProcessor.polydata_min_distance_segment_vectorized(polydata, start_vtk_point, end_vtk_point)
            return distance <= proximity_threshold, distance
        else:            # No intersection found
            return False, None

    # ----------------------------------------
    #  Area and Coloring Calculations
    # ----------------------------------------

    @staticmethod
    def make_point_color_array(polydata, rgb, name="Colors"):
        """
        Assign an RGB color (tuple of 3 ints 0-255) to every point of polydata
        without an explicit Python loop.
        """
        n = polydata.GetNumberOfPoints()
        if n == 0:
            return None

        # create a (n,3) uint8 numpy array filled by broadcasting
        arr = np.empty((n, 3), dtype=np.uint8)
        arr[:] = rgb  # broadcasting fills all rows with the rgb tuple

        # convert to a VTK unsigned char array
        vtk_arr = numpy_support.numpy_to_vtk(num_array=arr, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        vtk_arr.SetNumberOfComponents(3)
        vtk_arr.SetName(name)

        # attach as point scalars
        polydata.GetPointData().SetScalars(vtk_arr)
        return vtk_arr
    
    def calculate_area_of_collisions(self, actor, threshold, calc_area_only = True):
        """
        Calculate the surface area based on attached distance scalars.
        """
        polydata = actor.GetMapper().GetInput()

        clipper = vtk.vtkClipPolyData()
        polydata.GetPointData().SetActiveScalars("distances")
        clipper.SetInputData(polydata)
        clipper.SetValue(threshold)
        clipper.InsideOutOn()
        if not calc_area_only:
            clipper.GenerateClippedOutputOn()
        clipper.Update()
        if not calc_area_only:
            collision = clipper.GetOutput()
            good = clipper.GetClippedOutput()

        geom = vtk.vtkGeometryFilter()
        geom.SetInputConnection(clipper.GetOutputPort())
        geom.Update()

        mass = vtk.vtkMassProperties()
        mass.SetInputData(geom.GetOutput())
        area = mass.GetSurfaceArea()

        # print(f"Writing clipped skin to {self.folder_path+'/area_calc_clipped.vtp'} ...", end="")
        # writer = vtk.vtkXMLPolyDataWriter()
        # writer.SetFileName(self.folder_path+'/area_calc_clipped.vtp')
        # writer.SetInputData(geom.GetOutput())
        # writer.Write()
        # print("done.")

        polydata.GetPointData().SetActiveScalars("colors")

        if not calc_area_only:
            VTKProcessor.make_point_color_array(collision, (0, 0, 255), name="colors")
            VTKProcessor.make_point_color_array(good,      (255, 255, 0), name="colors")

            # append the two polydata objects
            append = vtk.vtkAppendPolyData()
            append.AddInputData(collision)
            append.AddInputData(good)
            append.Update()

            combined = append.GetOutput()

            # If needed: ensure the color array is active
            combined.GetPointData().SetActiveScalars("colors")

            actor.GetMapper().SetInputData(combined)
        
        return round(area / 100, 2)

    @staticmethod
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

    @staticmethod
    def apply_colors(structure, colors, actor, use_cells=False):
        arr = numpy_support.numpy_to_vtk(colors, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        arr.SetName("colors")
        if use_cells:
            structure.GetCellData().SetScalars(arr)
        else:
            structure.GetPointData().SetScalars(arr)
        structure.Modified()
        actor.GetMapper().ScalarVisibilityOn()

    @staticmethod
    def clip_polydata_by_distance(polydata: vtk.vtkPolyData, p: tuple, th: float) -> vtk.vtkPolyData:
        """
        Return a new vtkPolyData containing only the portion of `polydata`
        whose points are within distance `th` of point `p`.
        """
        # Sphere implicit function centered at p with radius th
        sphere = vtk.vtkSphere()
        sphere.SetCenter(*p)
        sphere.SetRadius(th)

        # Use vtkClipPolyData to clip away geometry outside the sphere.
        clipper = vtk.vtkClipPolyData()
        clipper.SetInputData(polydata)
        clipper.SetClipFunction(sphere)
        # Keep the inside of the implicit function (points with distance <= th)
        clipper.InsideOutOn()
        # Optional: generate clipped output (the removed portion) if needed:
        # clipper.GenerateClippedOutputOn()
        clipper.Update()

        # The result is a vtkPolyData
        clipped = vtk.vtkPolyData()
        clipped.ShallowCopy(clipper.GetOutput())
        return clipped        

    def clip_to_proximity_points(self, actor, target_center, structure_properties, use_cells=False):
        target = np.array(target_center)

        clipped = self.clip_polydata_by_distance(actor.GetMapper().GetInput(), target_center, self.args.length)

        actor.GetMapper().SetInputData(clipped)

        actor_data, positions, _, count = self.extract_actor_data(actor, use_cells)
        colors = np.full((count,3), [0,0,255])
        dist_array = np.full(count, self.args.diameter*2)

        point_indices = np.array(np.arange(clipped.GetNumberOfPoints(), dtype=np.int64))
        coordinates = np.array(positions)
        center = coordinates[np.argmin(np.linalg.norm(coordinates - target, axis=1))] if coordinates.size > 0 else (0, 0, 0)

        self.apply_colors(actor_data, colors, actor, use_cells)

        # dist_array = np.sqrt(dist_array)
        distances_vtkarray = numpy_support.numpy_to_vtk(dist_array, deep=True)
        distances_vtkarray.SetName("distances")
        if use_cells:
            actor_data.GetCellData().AddArray(distances_vtkarray)
        else:
            actor_data.GetPointData().AddArray(distances_vtkarray)

        return point_indices, count, center, coordinates

    def highlight_collision_free_points(self, actor, target_center, collision_locators, point_indices, use_cells=False):
        """
        Optimized function to color collision-free elements sequentially.
        """
        actor_data, positions, scalars, _ = self.extract_actor_data(actor, use_cells)
        coordinates = []
        
        ### distances = np.full_like(scalars, 10000) # np.nan)
        if use_cells:
            distances = numpy_support.vtk_to_numpy(actor_data.GetCellData().GetArray("distances"))
        else:
            distances = numpy_support.vtk_to_numpy(actor_data.GetPointData().GetArray("distances"))

        with tqdm(total=len(point_indices), desc="CALCULATING COLLISIONS", unit="collision") as pbar:
            for index in point_indices:
                collision, distance = self.check_collision(positions[index], target_center, collision_locators)
                if not collision:
                    scalars[index] = [255, 255, 0]  # Mark as collision-free
                    coordinates.append(positions[index])  # Add position if collision-free
                else:
                    if distance is not None:
                        distances[index] = distance

                pbar.update(1)  # Update progress

        self.apply_colors(actor_data, scalars, actor, use_cells)

        distances_vtkarray = numpy_support.numpy_to_vtk(distances, deep=True)
        distances_vtkarray.SetName("distances")
        if use_cells:
            actor_data.GetCellData().AddArray(distances_vtkarray)
        else:
            actor_data.GetPointData().AddArray(distances_vtkarray)
        actor_data.Modified()

        return len(coordinates), coordinates

    def highlight_collision_free_points_threadpool(self, actor, target_center, collision_locators, point_indices, use_cells=False):
        """
        Optimized function to color collision-free elements in parallel.
        """
        actor_data, positions, scalars, _ = self.extract_actor_data(actor, use_cells)

        def check_collision_idx(index):
            if not self.check_collision(positions[index], target_center, collision_locators):
                scalars[index] = [255, 255, 0]  # Mark as collision-free
                return positions[index]
            return None

        with tqdm(total=len(point_indices), desc="CALCULATING COLLISIONS", unit="collision") as pbar:
            with ThreadPoolExecutor() as executor:
                results = list(executor.map(check_collision_idx, point_indices))
                pbar.update(len(point_indices))  # Batch update progress

        coordinates = [r for r in results if r is not None]
        self.apply_colors(actor_data, scalars, actor, use_cells)
        return len(coordinates), coordinates

    # ----------------------------------------
    # Visualization and Screenshots
    # ----------------------------------------

    @staticmethod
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

    @staticmethod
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

    @staticmethod
    def render_and_save(renderer, render_window, camera_position, focal_point, output_path):
        """
        Render a scene off-screen and save it to a file.
        """
        # Configure the camera
        camera = renderer.GetActiveCamera()
        camera.SetFocalPoint(*focal_point)
        camera.SetPosition(*camera_position)
        camera.SetViewUp(0, 0, 1)
        
        # Render once to update the scene
        render_window.SetOffScreenRendering(1)
        render_window.SetSize(4000, 3000)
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
    
    def generate_image_path(self, idx, camera_distance, tidx=None):
        if tidx is None:
            tidx = getattr(self.args, "tumorindex", "unknown")
        base_dir = "images"   # oder was bei dir verwendet wird
        folder = os.path.join(base_dir, f"scan_{self.args.image}", f"tumor_{tidx}")
        os.makedirs(folder, exist_ok=True)
        filename = f"view_{idx}_dist_{camera_distance}.png"
        return os.path.join(folder, filename)

    def save_scene_screenshots(self, renderer, render_window, access_area_center, center_of_tumor, folder_path="./images/", camera_distance=200):
        """
        Save multiple camera views of the rendered scene with different rotations.
        """
        rotation_angles = np.arange(0, 360, 20).tolist()

        # Prepare render window
        os.makedirs(folder_path, exist_ok=True)

        # Calculate direction vector
        direction_vector = np.array(center_of_tumor) - np.array(access_area_center)
        direction_vector[2] = 0
        direction_vector /= np.linalg.norm(direction_vector)

        # Generate camera positions and save screenshots
        for idx, angle in enumerate(rotation_angles, start=1):
            output_path = self.generate_image_path(idx, camera_distance, tidx=self.args.tumorindex)
            camera_position = self.calculate_camera_position(direction_vector, center_of_tumor, camera_distance, angle)
            self.render_and_save(renderer, render_window, camera_position, center_of_tumor, output_path)

        print(f"\n\nSCREENSHOTS SAVED: {folder_path}\n")
