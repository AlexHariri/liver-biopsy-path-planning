import time
import os
import pandas as pd
import shutil
import re
import zipfile

from src.preparation.maps import TASKS, METRICS


# ---------- Utilities ----------

def create_data_paths(scan, file_name="output.nii.gz"):
    """Generate paths for raw, processed, and converted data."""
    raw = os.path.join("data", "raw", scan, file_name)
    processed = os.path.join("data", "processed", scan)
    converted = os.path.join("data", "converted", scan)
    return raw, processed, converted


def unzip_meshes(folder_path, target_zip_name):
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            # Look specifically for "MESHES_VTK.zip" files
            if file == target_zip_name:
                file_path = os.path.join(root, file)
                extract_path = root  # Extract in the same folder

                print(f"Unzipping: {file_path} to {extract_path}")

                # Unzip the file
                with zipfile.ZipFile(file_path, "r") as zip_ref:
                    zip_ref.extractall(extract_path)


def ensure_directory_exists(directory):
    """Create directory if it does not exist."""
    os.makedirs(directory, exist_ok=True)

def get_current_timestamp():
    """Get the current timestamp in a formatted string."""
    return time.strftime("%A - %d.%m.%y - %H:%M:%S", time.localtime())

def format_elapsed_time(start, end):
    """Format elapsed time as a string."""
    return f"{end - start:.2f}"

# ---------- Image Handling ----------

def clear_images():
    """Delete images in the converted data directory for each scan."""
    path = "data/converted"
    for scan in range(1, 21):
        remove_image_directory(scan, path)

def remove_image_directory(scan, base_path):
    """Remove the images directory for a specific scan."""
    dir_path = os.path.join(base_path, f"1.{scan}/images")
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
        print(f"Deleted: {dir_path}")
    else:
        print(f"Directory not found: {dir_path}")

# ---------- Decorators ----------

def timed_function(func):
    """Decorator to measure the execution time of a function."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        print(f"\n\n{func.__name__.upper()} took {format_elapsed_time(start_time, time.time())} seconds.")
        return result
    return wrapper

# ---------- Filtering ----------

def filter(file_name, task_id):
    """Filter log entries for a specific task."""

    file_path = f"./logs/{file_name}.csv"
    if not os.path.exists(file_path):
        print(f"Input file '{file_path}' does not exist.")
        return
    task_name = TASKS[task_id]["name"].upper()
    
    filter_txt(file_name, task_name)
    filter_csv(file_name, task_name)

def filter_txt(file_name, task_name):
    """Filter valid entries from a TXT file."""
    file_path = f"./logs/{file_name}.txt"
    with open(file_path, "r", encoding="utf-8") as file:
        log_lines = file.readlines()

    valid_entries = process_txt_lines(log_lines, task_name)
    output_path = f"./logs/{file_name}-clean.txt"
    save_filtered_entries(output_path, valid_entries)

def process_txt_lines(log_lines, task_name):
    """Process TXT lines and filter based on task name."""
    timestamp_pattern = re.compile(r"^[A-Z][a-z]+ - \d{2}\.\d{2}\.\d{2} - \d{2}:\d{2}")
    valid_entries, current_entry = [], []

    for line in log_lines:
        if timestamp_pattern.match(line):
            if current_entry and task_name in "".join(current_entry):
                valid_entries.append("".join(current_entry).strip())
            current_entry = []
        current_entry.append(line)

    if current_entry and task_name in "".join(current_entry):
        valid_entries.append("".join(current_entry).strip())

    return valid_entries

def filter_csv(file_name, task_name):
    """Filter valid entries from a CSV file."""
    file_path = f"./logs/{file_name}.csv"
    df, header = load_csv(file_path)
    valid_indices = process_csv_groups(df, task_name)
    output_path = f"./logs/{file_name}-clean.csv"
    save_filtered_csv(output_path, df, header, valid_indices)

def load_csv(file_path):
    """Load CSV data with a header."""
    with open(file_path, "r", encoding="utf-8") as file:
        header = file.readline().strip()
    df = pd.read_csv(file_path, header=None, skiprows=1)
    return df, header

def process_csv_groups(df, task_name):
    """Process CSV groups and filter based on task name."""
    timestamp_pattern = re.compile(r"^[A-Z][a-z]+ - \d{2}\.\d{2}\.\d{2} - \d{2}:\d{2}")
    entry_groups, current_group = [], []

    # Split the DataFrame into groups based on timestamps
    for index, row in df.iterrows():
        if timestamp_pattern.match(str(row.iloc[0])):
            if current_group:
                entry_groups.append(current_group)
            current_group = [index]
        else:
            current_group.append(index)
    if current_group:
        entry_groups.append(current_group)

    valid_indices = []

    # Filter groups where the task_name is present
    for group in entry_groups:
        # Convert the column to string and check for task_name
        group_df = df.iloc[group]  # Subset the group
        task_column = group_df.iloc[:, 5].astype(str)  # The "Task" column
        if task_column.str.contains(task_name, na=False).any():  # Check if task_name exists
            valid_indices.extend(group)

    return valid_indices


def save_filtered_csv(output_path, df, header, valid_indices):
    """Save filtered CSV data to a file."""
    ensure_directory_exists(os.path.dirname(output_path))
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(header + "\n")
    df.iloc[valid_indices].to_csv(output_path, mode="a", index=False, header=False)

def save_filtered_entries(output_path, entries):
    """Save filtered TXT entries to a file."""
    ensure_directory_exists(os.path.dirname(output_path))
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n\n".join(entries) + "\n")

# ---------- Logging ----------

def logging(start, end, task, args=None, amount_points_info=None, area=None, log_file_name="log"):
    """Log task execution to both TXT and CSV formats."""
    base_log_dir = "./logs"
    ensure_directory_exists(base_log_dir)
    logging_to_txt(start, end, task, args, amount_points_info, area, log_file_name, base_log_dir)
    logging_to_csv(start, end, task, args, amount_points_info, area, log_file_name)

def logging_to_txt(start, end, task, args, amount_points_info, area, log_file_name, base_log_dir):
    """Log task execution to a TXT file."""
    elapsed_time = format_elapsed_time(start, end)
    log_entry = format_txt_log_entry(elapsed_time, task, args, amount_points_info, area)
    log_path = os.path.join(base_log_dir, f"{log_file_name}.txt")
    with open(log_path, "a", encoding="utf-8") as file:
        file.write(log_entry)

def format_txt_log_entry(elapsed_time, task, args, amount_points_info, area):
    """Format a log entry for TXT logging."""
    timestamp = get_current_timestamp()
    task_message = format_task_message(task, amount_points_info, area)
    log_message = f"time: {elapsed_time} seconds"
    if args:
        targetstr = getattr(args, "targetstr", None)

        # Fallback: tumorindex oder targetpoint
        if not targetstr:
            tp = getattr(args, "targetpoint", None)
            if tp is not None:
                targetstr = str(tp)
            else:
                targetstr = f"tumor_{getattr(args, 'tumorindex', 'NA')}"

        info = (
            f"Scan: {args.image} - Spacing: {args.spacing} - Diameter: {args.diameter} "
            f"- Length: {args.length} - Target: {targetstr}"
        )
        return f"\n{timestamp}\n{info}\n\n   {task_message}\n   {log_message}\n\n"
    return f"   {task_message}\n   {log_message}\n\n"

def format_task_message(task, amount_points_info, area):
    """Format task-specific message."""
    task_message = TASKS[task]["name"].upper()
    if amount_points_info:
        current, total = amount_points_info
        if total:
            percentage = f"{(current / total) * 100:.2f}%"
            task_message += f" [{current}/{total}] {percentage}"
    if area is not None:
        task_message += f" - area size: {area}cm²"
    return task_message

def logging_to_csv(start, end, task, args, amount_points_info, area, log_file_name):
    """Log task execution to a CSV file."""
    log_path = f"./logs/{log_file_name}.csv"
    header, entries = prepare_csv_data(start, end, task, args, amount_points_info, area)
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as file:
            file.write(",".join(header) + "\n")
    with open(log_path, "a", encoding="utf-8") as file:
        for entry in entries:
            file.write(",".join(map(str, entry)) + "\n")  # Ensure all elements are strings

_last_args = None

def prepare_csv_data(start, end, task, args, amount_points_info, area):
    """Prepare CSV header and a single fully filled data entry."""

    global _last_args

    header = [
        METRICS["timestamp"],
        METRICS["scan"],
        METRICS["diam"],
        METRICS["len"],
        METRICS["tumor"],
        METRICS["task"],
        METRICS["time"],
        METRICS["pts"],
        METRICS["total_pts"],
        METRICS["perc"],
        METRICS["area"]
    ]

    timestamp = get_current_timestamp()
    elapsed_time = format_elapsed_time(start, end)
    task_name = TASKS[task]["name"]

    current, total = amount_points_info or (None, None)
    percentage = f"{(current / total) * 100:.2f}" if total else ""

    # remember args if provided
    if args is not None:
        _last_args = args

    args_use = args if args is not None else _last_args

    scan = getattr(args_use, "image", "")
    diameter = getattr(args_use, "diameter", "")
    length = getattr(args_use, "length", "")

    tumor = ""
    if args_use:
        tumor = getattr(args_use, "targetstr", None)
        if not tumor:
            tp = getattr(args_use, "targetpoint", None)
            if tp is not None:
                tumor = str(tp)
            else:
                tumor = str(getattr(args_use, "tumorindex", ""))

    entry = [
        timestamp,
        scan,
        diameter,
        length,
        tumor,
        task_name,
        elapsed_time,
        str(current or ""),
        str(total or ""),
        percentage,
        f"{area:.2f}" if area else ""
    ]

    return header, [entry]