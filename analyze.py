import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from src.preparation.utils import filter
from src.preparation.maps import METRICS, TASKS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze correlations or create bar charts between metrics in a CSV file."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Name of the input CSV file (without extension).",
    )
    parser.add_argument(
        "-i2",
        "--input2",
        required=False,
        help="Name of the second input CSV file (without extension).",
    )
    parser.add_argument(
        "-1", "--metric_y", help="Abbreviation or full name for the y-axis metric."
    )
    parser.add_argument(
        "-2", "--metric_x", help="Abbreviation or full name for the x-axis metric."
    )
    parser.add_argument(
        "-t",
        "--task",
        help="Task ID (e.g., 'task-13') to analyze. If not provided, all tasks will be included.",
    )
    parser.add_argument(
        "--start-task",
        help="Start task ID for bar chart range (e.g., 'task-1').",
    )
    parser.add_argument(
        "--end-task",
        help="End task ID for bar chart range (e.g., 'task-13').",
    )
    parser.add_argument(
        "-f",
        "--filter",
        action="store_true",
        help="Choose to filter the CSV file before processing it.",
    )
    parser.add_argument(
        "-v",
        "--visualize",
        action="store_true",
        help="Choose to show the graph after plotting it.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["barchart", "correlation", "compare", "histogram", "compare_points", "compare_area", "compare_coverage","table"],
        required=True,
        help="Select the mode of analysis: 'barchart' or 'correlation'.",
    )
    parser.add_argument("--relative", action="store_true", help="Normalize points relative to total skin points in Task-12.")
    return parser.parse_args()

def get_points_label(task):
    """
    Returns concise labels for 'pts' and 'total_pts' based on the task.
    
    Args:
        task (str): The task ID (e.g., 'task-12', 'task-13').
    
    Returns:
        dict: A dictionary with labels for 'pts' and 'total_pts'.
    """
    if task == "task-12":
        return {
            "pts": "Proximity Points",
            "total_pts": "All Skin Points"
        }
    elif task == "task-13":
        return {
            "pts": "Access Points",
            "total_pts": "Proximity Points"
        }
    else:
        return {
            "pts": "Current Points",
            "total_pts": "Total Points"
        }


def load_csv(file_path):
    """Load and validate the CSV file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File '{file_path}' not found.")
    return pd.read_csv(file_path)


def prepare_data_for_task(df, task_id):
    """
    Prepare data for the specified task ID by merging parent and task-specific rows.
    """
    task_name = TASKS[task_id]["name"].upper()  # Get the task name in uppercase
    df = propagate_parent_metrics(df)  # Propagate parent metrics to subrows
    task_column = METRICS["task"]  # Column that holds task names

    # Filter rows matching the task name
    task_data = filter_task_rows(df, task_column, task_name)

    return task_data

def propagate_parent_metrics(df):
    """
    Propagate parent metrics (like Timestamp, Scan, etc.) to all subrows.
    """
    parent_columns = [
        METRICS["timestamp"],
        METRICS["scan"],
        METRICS["diam"],
        METRICS["len"],
        METRICS["tumor"],
    ]
    # Fill down (propagate) parent-level data
    df[parent_columns] = df[parent_columns].ffill()
    return df


def filter_task_rows(df, task_column, task_name):
    """
    Filter rows in an entry that match the specified task name.
    """
    # Fill NaNs in the Task column with empty strings and convert to strings

    df[task_column] = df[task_column].fillna("").astype(str)

    # Match rows where the Task matches the task_name
    filtered_rows = df[df[task_column].str.upper() == task_name]

    return filtered_rows


def validate_metrics(df, metric_x, metric_y):
    """
    Ensure the specified metrics exist in the DataFrame.
    """

    if metric_x not in df.columns:
        print(f"metric '{metric_x}' not found in the data.")
        return

    if metric_y not in df.columns:
        print(f"metric '{metric_y}' not found in the data.")
        return

    return df[[metric_x, metric_y]].dropna()


def plot_correlation(df, metric_x, metric_y, args):
    """
    Plot correlation between two metrics.
    """

    # Get task-specific or default labels for the metrics
    task_id = args.task
    labels = get_points_label(task_id)
    metric_x_label = labels.get(args.metric_x, METRICS.get(args.metric_x, args.metric_x))
    metric_y_label = labels.get(args.metric_y, METRICS.get(args.metric_y, args.metric_y))

    # Check if one of the columns is constant
    if df[metric_y].nunique() == 1:
        correlation = 0  # No correlation if one metric is constant
        constant_value = df[metric_y].iloc[0]  # Extract the constant value

        print(f"The {metric_y_label} is constant with value: {constant_value}")
    else:
        correlation = df[metric_x].corr(df[metric_y])  # Calculate correlation normally

    # Plot using seaborn
    plot = sns.lmplot(
        x=metric_x,
        y=metric_y,
        data=df,
        aspect=1.5,
        scatter_kws={"s": 50, "alpha": 0.7},  # Customize scatter points
    )

    # Adjust the title and labels
    plot.fig.suptitle(
        f"Trend between {metric_x_label} and {metric_y_label}\nCorrelation: {correlation:.2f}",
        fontsize=14,
    )
    plot.fig.subplots_adjust(top=0.85)
    plot.set_axis_labels(metric_x_label, metric_y_label)

    if df[metric_y].nunique() == 1:
        plt.ylim(
            constant_value, constant_value
        )  # Narrow y-axis range around constant value

    plt.xlabel(metric_x_label)
    plt.ylabel(metric_y_label)
    plt.grid(True)

    if args.visualize:
        plt.show()

    return plot



def save_plot(plot, args):
    """
    Save the plot to the specified path, ensuring the directory exists.
    """
    output_dir = f"./plots/{args.input}"
    os.makedirs(output_dir, exist_ok=True)  # Ensure the directory exists

    output_path = f"{output_dir}/{args.metric_x}-{args.metric_y}-{args.task}-plot.png"
    plot.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n\tPlot saved to {output_dir}\n\n")


def analyze_correlation(args):
    """
    Main function to analyze correlation between metrics for a specified task.
    """
    # Load and preprocess data
    input_csv_path = f"./logs/{args.input}-clean.csv"
    df = load_csv(input_csv_path)

    # Prepare data for the specified task
    task_data = prepare_data_for_task(df, args.task)

    # Resolve metric names
    metric_x = METRICS.get(args.metric_x, args.metric_x)
    metric_y = METRICS.get(args.metric_y, args.metric_y)

    if df[metric_x] is None or df[metric_y] is None:
        print("either metric doesnt exist")
        return

    # Validate metrics and prepare filtered data
    filtered_data = validate_metrics(task_data, metric_x, metric_y)

    # Plot correlation
    plt = plot_correlation(filtered_data, metric_x, metric_y, args)

    save_plot(plt, args)


def create_bar_graph(file_name, first_task, last_task):
    # Load the CSV data
    file_path = f"./logs/{file_name}.csv"  # Replace with your CSV file path
    df = load_csv(file_path)

    # Map task names to task IDs for filtering
    task_column = METRICS["task"]
    time_column = METRICS["time"]

    # Extract tasks in the specified range
    task_keys = list(TASKS.keys())
    start_index = task_keys.index(first_task)
    end_index = task_keys.index(last_task) + 1
    selected_tasks = task_keys[start_index:end_index]

    # Filter rows for the selected tasks
    filtered_df = df[df[task_column].isin([TASKS[task]["name"] for task in selected_tasks])]

    # Convert task names to title case
    filtered_df[task_column] = filtered_df[task_column].str.title()

    # Prepare data for plotting
    filtered_df = filtered_df[[task_column, time_column]].dropna()
    filtered_df[time_column] = filtered_df[time_column].astype(float)

    # Create the bar plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x=task_column, y=time_column, data=filtered_df, palette="viridis")

    # Customize the plot
    plt.title(f"Elapsed Time for Tasks", fontsize=14)

    plt.xlabel("", fontsize=12)
    plt.ylabel("Elapsed Time (s)", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Save and show the plot
    output_path = f"./plots/elapsed_time/{file_name}.png"
    os.makedirs("./plots/elapsed_time/", exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Bar graph saved to {output_path}")

def compare_tasks_between_files(file1, file2, first_task, last_task):
    # Load the CSV data from both files
    file_path1 = f"./logs/{file1}.csv"
    file_path2 = f"./logs/{file2}.csv"

    df1 = load_csv(file_path1)
    df2 = load_csv(file_path2)

    # Map task names to task IDs for filtering
    task_column = METRICS["task"]
    time_column = METRICS["time"]

    # Extract tasks in the specified range
    task_keys = list(TASKS.keys())
    start_index = task_keys.index(first_task)
    end_index = task_keys.index(last_task) + 1
    selected_tasks = task_keys[start_index:end_index]

    # Filter rows for the selected tasks in both dataframes
    filtered_df1 = df1[df1[task_column].isin([TASKS[task]["name"] for task in selected_tasks])]
    filtered_df2 = df2[df2[task_column].isin([TASKS[task]["name"] for task in selected_tasks])]

    # Add a label column to distinguish between the two files
    filtered_df1["Source"] = os.path.basename(file1)
    filtered_df2["Source"] = os.path.basename(file2)

    # Combine both filtered dataframes
    combined_df = pd.concat([filtered_df1, filtered_df2], ignore_index=True)

    # Prepare data for plotting
    combined_df = combined_df[[task_column, time_column, "Source"]].dropna()
    combined_df[time_column] = combined_df[time_column].astype(float)

    # Create the bar plot
    plt.figure(figsize=(12, 8))
    sns.barplot(
        x=task_column,
        y=time_column,
        hue="Source",
        data=combined_df,
        palette="muted",
        ci=None
    )

    # Customize the plot
    plt.title(f"Task Comparison Between {file1} and {file2}", fontsize=16)
    plt.xlabel("Task", fontsize=14)
    plt.ylabel("Elapsed Time (s)", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="File", loc="upper right")
    plt.tight_layout()

    # Save and show the plot
    output_path = f"./plots/task_comparison/{file1}_vs_{file2}.png"
    os.makedirs("./plots/task_comparison/", exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Comparison bar graph saved to {output_path}")

def generate_runtime_table(file_name):
    """
    Generate a table showing the average runtime for each task stage.

    Args:
        file_name (str): Name of the input CSV file (without extension).
    """
    # Load the CSV file
    file_path = f"./logs/{file_name}.csv"
    df = load_csv(file_path)

    # Resolve task and time column names using METRICS mapping
    task_column = METRICS["task"]
    time_column = METRICS["time"]

    # Group by task and calculate the average runtime
    avg_runtime_df = df.groupby(task_column)[time_column].mean().reset_index()
    avg_runtime_df.columns = ["Task", "Average Runtime (s)"]

    # Display the table using pandas
    print("\nAverage Runtime per Task Stage:\n")
    print(avg_runtime_df.to_string(index=False))


def compare_runtime_files(file_obb, file_classic, output_file="f-runtime_comparison.csv"):
    """
    Compare runtime data from OBB and Classic methods by summing task runtimes for each needle length.
    
    Args:
        file_obb (str): Name of the CSV file for OBB runtime data (without extension).
        file_classic (str): Name of the CSV file for Classic runtime data (without extension).
        output_file (str): Name of the output CSV file.
    
    Returns:
        None
    """
    # Load CSV files
    path_obb = f"./logs/{file_obb}.csv"
    path_classic = f"./logs/{file_classic}.csv"
    
    if not os.path.exists(path_obb) or not os.path.exists(path_classic):
        print("Error: One or both input files do not exist.")
        return
    
    df_obb = load_csv(path_obb)
    df_classic = load_csv(path_classic)

    # Resolve metric names using METRICS mapping
    length_col = METRICS["len"]
    time_col = METRICS["time"]

    # Group by Length and sum task runtimes
    df_obb_grouped = df_obb.groupby(length_col)[time_col].sum().reset_index()
    df_classic_grouped = df_classic.groupby(length_col)[time_col].sum().reset_index()

    # Merge the grouped dataframes on Length
    merged_df = pd.merge(df_obb_grouped, df_classic_grouped, on=length_col, suffixes=("_obb", "_classic"))

    # Calculate the ratio of Classic to OBB runtimes
    merged_df["Ratio (Classic / OBB)"] = merged_df[f"{time_col}_classic"] / merged_df[f"{time_col}_obb"]

    # Save the result as a CSV file
    output_path = f"./logs/{output_file}"
    merged_df.to_csv(output_path, index=False)
    print(f"Runtime comparison table saved to {output_path}")

def compare_runtime_ratio_histogram(file1, file2):
    path1 = f"./logs/{file1}.csv"
    path2 = f"./logs/{file2}.csv"

    df1 = load_csv(path1)
    df2 = load_csv(path2)

    length_col = METRICS["len"]
    time_col = METRICS["time"]

    df1_grouped = df1.groupby(length_col)[time_col].sum().reset_index()
    df2_grouped = df2.groupby(length_col)[time_col].sum().reset_index()

    merged_df = pd.merge(df1_grouped, df2_grouped, on=length_col, suffixes=("_obb", "_classic"))
    merged_df["Ratio (Classic / OBB)"] = merged_df[f"{time_col}_classic"] / merged_df[f"{time_col}_obb"]

    plt.figure(figsize=(10, 6))
    sns.histplot(merged_df["Ratio (Classic / OBB)"], bins=10, kde=True)
    plt.title("Runtime Ratio Distribution: Classic vs OBB")
    plt.xlabel("Ratio (Classic / OBB)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()

    output_path = "./plots/runtime_ratio_histogram.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Histogram saved to {output_path}")

def compare_points(file1, file2):
    path1 = f"./logs/{file1}.csv"
    path2 = f"./logs/{file2}.csv"

    df1 = load_csv(path1)
    df2 = load_csv(path2)

    length_col = METRICS["len"]
    points_col = METRICS["pts"]

    df1_grouped = df1.groupby(length_col)[points_col].sum().reset_index()
    df2_grouped = df2.groupby(length_col)[points_col].sum().reset_index()

    merged_df = pd.merge(df1_grouped, df2_grouped, on=length_col, suffixes=("_obb", "_classic"))

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=f"{points_col}_classic", y=f"{points_col}_obb", data=merged_df)
    plt.plot([0, merged_df[f"{points_col}_classic"].max()], [0, merged_df[f"{points_col}_obb"].max()], 'r--')
    plt.title("Points Processed: Classic vs OBB")
    plt.xlabel("Classic Points Processed")
    plt.ylabel("OBB Points Processed")
    plt.grid(True)
    plt.tight_layout()

    output_path = "./plots/points_comparison.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Points comparison plot saved to {output_path}")

def compare_area(file1, file2):
    path1 = f"./logs/{file1}.csv"
    path2 = f"./logs/{file2}.csv"

    df1 = load_csv(path1)
    df2 = load_csv(path2)

    length_col = METRICS["len"]
    area_col = METRICS["area"]

    df1_grouped = df1.groupby(length_col)[area_col].sum().reset_index()
    df2_grouped = df2.groupby(length_col)[area_col].sum().reset_index()

    merged_df = pd.merge(df1_grouped, df2_grouped, on=length_col, suffixes=("_obb", "_classic"))

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=f"{area_col}_classic", y=f"{area_col}_obb", data=merged_df)
    plt.plot([0, merged_df[f"{area_col}_classic"].max()], [0, merged_df[f"{area_col}_obb"].max()], 'r--')
    plt.title("Area Size: Classic vs OBB")
    plt.xlabel("Classic Area Size (cm²)")
    plt.ylabel("OBB Area Size (cm²)")
    plt.grid(True)
    plt.tight_layout()

    output_path = "./plots/area_comparison.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Area size comparison plot saved to {output_path}")

def compare_coverage(file1, file2):
    path1 = f"./logs/{file1}.csv"
    path2 = f"./logs/{file2}.csv"

    df1 = load_csv(path1)
    df2 = load_csv(path2)

    length_col = METRICS["len"]
    perc_col = METRICS["perc"]

    df1_grouped = df1.groupby(length_col)[perc_col].mean().reset_index()
    df2_grouped = df2.groupby(length_col)[perc_col].mean().reset_index()

    plt.figure(figsize=(10, 6))
    plt.plot(df1_grouped[length_col], df1_grouped[perc_col], label="OBB", marker='o')
    plt.plot(df2_grouped[length_col], df2_grouped[perc_col], label="Classic", marker='o')
    plt.title("Coverage Percentage: Classic vs OBB")
    plt.xlabel("Needle Length (mm)")
    plt.ylabel("Coverage Percentage (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = "./plots/coverage_comparison.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Coverage comparison plot saved to {output_path}")

def compare_histogram(file1, file2, metric, task_id="task-13"):
    """
    Erstellt ein Histogramm der Differenz der gefundenen Punkte zwischen OBB und Classic für einen spezifischen Task.
    
    Args:
        file1 (str): Name der ersten CSV-Datei (z. B. OBB-Methode).
        file2 (str): Name der zweiten CSV-Datei (z. B. Classic-Methode).
        task_id (str): Task-ID, für die die Analyse durchgeführt wird.
    """
    path1 = f"./logs/{file1}.csv"
    path2 = f"./logs/{file2}.csv"

    # CSV-Dateien laden
    df1 = load_csv(path1)
    df2 = load_csv(path2)

    # Task-spezifische Daten extrahieren
    task_data1 = prepare_data_for_task(df1, task_id)
    task_data2 = prepare_data_for_task(df2, task_id)

    # Spaltennamen auflösen
    length_col = METRICS["len"]
    metric_col = METRICS[metric]

    # Nach Länge gruppieren und die Punkte summieren
    df1_grouped = task_data1.groupby(length_col)[metric_col].sum().reset_index()
    df2_grouped = task_data2.groupby(length_col)[metric_col].sum().reset_index()

    # Zusammenführen der beiden DataFrames anhand der Länge
    merged_df = pd.merge(df1_grouped, df2_grouped, on=length_col, suffixes=("_obb", "_classic"))

    # Differenz der Punkte berechnen
    merged_df["Difference (Classic - OBB)"] = merged_df[f"{metric_col}_classic"] - merged_df[f"{metric_col}_obb"]

    # Histogramm erstellen
    plt.figure(figsize=(10, 6))
    sns.histplot(merged_df["Difference (Classic - OBB)"], bins=10, kde=True)
    plt.title(f"Histogram of {metric} Difference (Classic - OBB) for {task_id}")
    plt.xlabel(f"Difference in {metric}")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()

    # Diagramm speichern
    output_path = f"./plots/points_difference_histogram_{task_id}.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Histogram saved to {output_path}")

def plot_histogram_of_differences(file_obb, file_classic, task_id, metric, relative):
    """
    Plot histogram of differences between Classic and OBB methods for the given metric.
    
    Args:
        file_obb (str): CSV file for OBB method.
        file_classic (str): CSV file for Classic method.
        task_id (str): Task ID to analyze.
        metric (str): Metric to compare.
        relative (bool): Whether to normalize values.
    """
    path_obb = f"./logs/{file_obb}.csv"
    path_classic = f"./logs/{file_classic}.csv"

    # Load data
    df_obb = load_csv(path_obb)
    df_classic = load_csv(path_classic)

    # Prepare data
    task_obb_data, task_classic_data, metric_col = prepare_data_for_histogram(df_obb, df_classic, task_id, metric, relative)

    # Compute the difference (Classic - OBB)
    differences = task_classic_data.set_index("Scan")[metric_col] - task_obb_data.set_index("Scan")[metric_col]

    # Plot histogram
    plt.figure(figsize=(5, 3))
    sns.histplot(differences, bins="auto", kde=True)
    plt.xlabel(f"Difference in Relative Access Points (%)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()

    # Save and show
    output_path = f"./plots/{metric_col}_difference_histogram_{task_id}.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Histogram saved to {output_path}")

def extract_task_data(df, task_name, metric, normalize):
    """Extracts Task-13 data and normalizes if needed."""
    df_task = df[df["Task"] == task_name].copy()
    if normalize:
        df_task["Relative Points (%)"] = df_task[metric] / df_task["Total Points"] * 100
        return df_task.set_index("Scan")["Relative Points (%)"]
    return df_task.set_index("Scan")[metric]

def plot_histogram(input, input2, metric, relative):

    input = "logs/" + input + "-clean.csv"
    input2 = "logs/" + input2 + "-clean.csv"

        # Load data
    df_obb = load_csv(input)
    df_classic = load_csv(input2)

    metric = METRICS[metric]
    task_13 = TASKS["task-13"]["name"]

    # Extract Task-13 data
    obb_data = extract_task_data(df_obb,task_13, metric, relative)
    classic_data = extract_task_data(df_classic, task_13, metric, relative)

    # Compute differences (Classic - OBB)
    differences = (classic_data - obb_data).dropna()


    plt.figure(figsize=(7, 5))

    n = 10
    
    min_bin = np.floor(differences.min() / n) * n  # Round down to nearest 5
    max_bin = np.ceil(differences.max() / n) * n   # Round up to nearest 5
    bins = np.arange(min_bin, max_bin + n, n)
    plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)  # Apply grid only to y-axis in background
    sns.histplot(differences, bins=bins, kde=True, stat="percent", zorder=2)  # Ensure bars are drawn above grid


    xlabel = f"Difference in elapsed time (s)"
    plt.xlabel(xlabel, fontsize=14)
    
    plt.ylabel("Percentage of cases (%)",fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    output_path = f"./plots/{metric}_{'relative_' if relative else ''}histogram_task-13.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.show()
    print(f"Histogram saved to {output_path}")


# SETUP FUNCTIONS
def execute(metric, task):
    """analyze correlation between *metric* and all relevant other metrics"""

    args = parse_args()

    args.metric_y = "time"
    args.metric_x = metric
    args.task = task
    analyze_correlation(args)

    args.metric_y = "area"
    args.metric_x = metric
    args.task = task
    analyze_correlation(args)

    args.metric_y = "perc"
    args.metric_x = metric
    args.task = task
    analyze_correlation(args)

    args.metric_y = "pts"
    args.metric_x = metric
    args.task = task
    analyze_correlation(args)

    args.metric_y = "total_pts"
    args.metric_x = metric
    args.task = task
    analyze_correlation(args)

    if metric == "len":
        pass
    else:
        args.metric_y = "len"
        args.metric_x = metric
        args.task = task
        analyze_correlation(args)

    if metric == "diam":
        pass
    else:
        args.metric_y = "diam"
        args.metric_x = metric
        args.task = task
        analyze_correlation(args)

def main():
    args = parse_args()

    if args.filter:
        # Default to 'task-13' for filtering if no task is specified
        task_to_filter = args.task if args.task else "task-13"
        filter(args.input, task_to_filter)

    if args.mode == "barchart":
        # Determine the task range for the bar chart
        first_task = args.start_task if args.start_task else "task-1"
        last_task = args.end_task if args.end_task else "task-13"
        create_bar_graph(args.input, first_task, last_task)

    elif args.mode == "correlation":
        # Ensure metric_x and metric_y are provided for correlation analysis
        if not args.metric_x or not args.metric_y:
            print("Error: For correlation analysis, you must specify -1 and -2.")
            return

        analyze_correlation(args)

    elif args.mode == "compare":
        if not args.input2:
            print("Error: Please provide a second input file for comparison using -i2.")
            return
        compare_tasks_between_files(args.input, args.input2, "task-13", "task-13")

    elif args.mode == "histogram":
        plot_histogram(args.input, args.input2, args.metric_y, args.relative)
    elif args.mode == "compare_points":
        compare_points(args.input, args.input2)
    elif args.mode == "compare_area":
        compare_area(args.input, args.input2)
    elif args.mode == "compare_coverage":
        compare_coverage(args.input, args.input2)
    elif args.mode == "table":
        # Generate the runtime table
        generate_runtime_table(args.input)

    else:
        print("Unsupported mode.")


if __name__ == "__main__":

    """
    Suggested Metric Pairs:
        Elapsed Time (s) vs. Length
        To see how increasing length impacts time taken.

        Elapsed Time (s) vs. Current Points
        To examine if more points processed correlate with increased time.

        Elapsed Time (s) vs. Total Points
        To check the effect of total workload on elapsed time.

        Percentage (%) vs. Length
        To understand whether longer lengths achieve higher completion percentages.

        Current Points vs. Total Points
        To see if the current processed points are proportional to the total points.

        Elapsed Time (s) vs. Diameter
        To explore if diameter impacts processing time.

        Percentage (%) vs. Elapsed Time (s)
        To determine if a higher percentage is achieved at the cost of more time.

    Example:
        python analyze.py -i "diameters" -t "task-13" -1 "diam" -2 "time"

    """
    main()
