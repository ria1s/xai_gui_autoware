import marimo

__generated_with = "0.17.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import altair as alt
    from pathlib import Path
    mo._runtime.context.get_context().marimo_config["runtime"]["output_max_bytes"] = 10000000000
    return Path, alt, mo, pl


@app.cell
def _():
    from config import ROOT_DIR, VIDEO_DIR, ROSBAG_DIR, MODEL_PATH, LOGS_DIR, XAI_OUTPUT_DIR
    # Create directories if they don't exist
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    ROSBAG_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    XAI_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_LABEL = "Baseline (clean)"
    return BASELINE_LABEL, LOGS_DIR, MODEL_PATH, ROSBAG_DIR, ROOT_DIR, VIDEO_DIR, XAI_OUTPUT_DIR


@app.cell
def _(BASELINE_LABEL, LOGS_DIR, pl):
    df_experiments = (
        pl.read_csv(str(LOGS_DIR / "experiment_parameters.csv"))
        .with_columns(
            [
                pl.col("noise_enabled").cast(pl.Boolean),
                pl.col("spoof_enabled").cast(pl.Boolean),
                pl.col("weather_enabled").cast(pl.Boolean),
                pl.col("spoof_active_layers").fill_null("").alias("spoof_layers_raw"),
                pl.col("weather_time_of_day").fill_null("Unknown").alias("weather_state"),
            ]
        )
        .with_columns(
            pl.when(
                (pl.col("spoof_enabled"))
                & (pl.col("spoof_layers_raw").str.len_chars() > 0)
            )
            .then(pl.col("spoof_layers_raw").str.split("|"))
            .otherwise(pl.lit([]))
            .alias("spoof_state_list")
        )
    )

    df_detections = pl.read_csv(str(LOGS_DIR / "traffic_sign_experiments.csv"))

    df = (
        df_experiments.join(df_detections, on=["session_id", "experiment_id"])
        .with_columns(
            [
                pl.when(pl.col("noise_enabled"))
                .then(
                    pl.col("noise_type")
                    .fill_null("Noise")
                    .str.replace("_", " ")
                    .str.to_titlecase()
                )
                .otherwise(None)
                .alias("noise_component"),
                pl.when(pl.col("spoof_state_list").list.len() > 0)
                .then(pl.col("spoof_state_list").list.sort().list.join("+"))
                .otherwise(None)
                .alias("spoof_component"),
                pl.when(pl.col("weather_state") == "Day")
                .then(None)
                .otherwise(pl.col("weather_state"))
                .alias("weather_component"),
            ]
        )
        .with_columns(
            pl.when(
                pl.col("noise_component").is_null()
                & pl.col("spoof_component").is_null()
                & pl.col("weather_component").is_null()
            )
            .then(pl.lit(BASELINE_LABEL))
            .otherwise(
                pl.concat_str(
                    [
                        pl.col("noise_component"),
                        pl.col("spoof_component"),
                        pl.col("weather_component"),
                    ],
                    separator="&",
                    ignore_nulls=True,
                )
            )
            .alias("parameter_label")
        )
    )

    df.head().to_pandas()
    return (df,)


@app.cell
def _(mo):
    mo.md(
        """
    ### Notebook guide
    - **Route & label filters**: select a route, narrow to a specific traffic sign, and adjust the distance bin size to aggregate detections.
    - **Confidence vs. distance**: inspect how mean detection confidence shifts across distance buckets for each parameter configuration.
    - **Detection metrics**: compare precision, recall, accuracy, and F1 across experiment parameters.
    - **XAI video renderer**: choose an attribution method and render a Grad-CAM style overlay video for the selected session.
    """
    )
    return


@app.cell
def _(df, mo):
    route_types = sorted(df.get_column("route_type").unique().to_list())
    default_route = route_types[0] if route_types else None
    route_selector = mo.ui.dropdown(route_types, value=default_route, label="Route")
    bin_slider = mo.ui.slider(start=1, stop=25, value=5, step=1, label="Distance bin (m)")
    return bin_slider, route_selector


@app.cell
def _(df, mo, pl, route_selector):
    if route_selector.value is None:
        label_candidates = (
            df.get_column("label").drop_nulls().unique().to_list()
            if df.height > 0
            else []
        )
    else:
        filtered = df.filter(pl.col("route_type") == route_selector.value)
        label_candidates = (
            filtered.get_column("label").drop_nulls().unique().to_list()
            if filtered.height > 0
            else []
        )

    label_candidates = sorted(label_candidates)
    options = ["All labels"] + label_candidates if label_candidates else ["All labels"]
    default_value = "All labels" if "All labels" in options else (options[0] if options else None)

    label_selector = mo.ui.dropdown(
        options,
        value=default_value,
        label="Traffic sign",
    )
    return (label_selector,)


@app.cell
def _(bin_slider, label_selector, mo, route_selector):
    mo.vstack(
        [
            mo.md(
                """
                ### Route & label filters
                Choose a route to subset experiments, optionally focus on a single traffic sign label, and adjust the distance bin slider to control how detections are aggregated. These selections drive the confidence and metric summaries below.
                """
            ),
            mo.hstack([route_selector, label_selector, bin_slider]),
        ]
    )
    return


@app.cell
def _(BASELINE_LABEL, bin_slider, df, label_selector, pl, route_selector):
    route_value = route_selector.value
    label_value = label_selector.value
    bin_size = int(bin_slider.value)

    filtered_route = (
        df if route_value is None else df.filter(pl.col("route_type") == route_value)
    )
    filtered_confidence = filtered_route
    if label_value != "All labels":
        filtered_confidence = filtered_confidence.filter(pl.col("label") == label_value)

    confidence_schema = {
        "parameter": pl.Utf8,
        "distance_bin": pl.Float64,
        "mean_confidence": pl.Float64,
        "std_confidence": pl.Float64,
        "detections": pl.Int64,
    }
    metrics_schema = {
        "parameter": pl.Utf8,
        "experiments": pl.Int64,
        "metric": pl.Utf8,
        "value": pl.Float64,
    }

    available_parameters = (
        filtered_route.select("parameter_label")
        .unique()
        .to_series(0)
        .to_list()
    )
    parameter_order = (
        [BASELINE_LABEL] if BASELINE_LABEL in available_parameters else []
    ) + sorted(
        [label for label in available_parameters if label != BASELINE_LABEL]
    )
    order_map = {label: idx for idx, label in enumerate(parameter_order)}

    distance_bin_expr = ((pl.col("distance") / bin_size).floor() * bin_size).alias(
        "distance_bin"
    )

    confidence_summary = (
        filtered_confidence.with_columns(distance_bin_expr)
        .group_by(["parameter_label", "distance_bin"])
        .agg(
            [
                pl.mean("confidence").alias("mean_confidence"),
                pl.std("confidence").alias("std_confidence"),
                pl.len().alias("detections"),
            ]
        )
        .rename({"parameter_label": "parameter"})
        .with_columns(
            pl.col("parameter")
            .map_elements(lambda label: order_map.get(label, 999), return_dtype=pl.Int64)
            .alias("_order")
        )
        .sort(["_order", "distance_bin"])
        .drop("_order")
    )

    metrics_cols = [
        "route_true_positive",
        "route_false_positive",
        "route_true_negative",
        "route_false_negative",
    ]

    experiment_metrics = (
        filtered_route.select(
            ["session_id", "experiment_id", "parameter_label"] + metrics_cols
        )
        .unique(subset=["session_id", "experiment_id"])
        .rename(
            {
                "route_true_positive": "tp",
                "route_false_positive": "fp",
                "route_true_negative": "tn",
                "route_false_negative": "fn",
            }
        )
        .with_columns(
            (pl.col("tp") + pl.col("fp") + pl.col("tn") + pl.col("fn")).alias("total")
        )
        .with_columns(
            [
                pl.when((pl.col("tp") + pl.col("fp")) > 0)
                .then(pl.col("tp") / (pl.col("tp") + pl.col("fp")))
                .otherwise(None)
                .alias("precision"),
                pl.when((pl.col("tp") + pl.col("fn")) > 0)
                .then(pl.col("tp") / (pl.col("tp") + pl.col("fn")))
                .otherwise(None)
                .alias("recall"),
                pl.when(pl.col("total") > 0)
                .then((pl.col("tp") + pl.col("tn")) / pl.col("total"))
                .otherwise(None)
                .alias("accuracy"),
            ]
        )
        .with_columns(
            pl.when((pl.col("precision") + pl.col("recall")) > 0)
            .then(
                2
                * pl.col("precision")
                * pl.col("recall")
                / (pl.col("precision") + pl.col("recall"))
            )
            .otherwise(None)
            .alias("f1_score")
        )
    )

    parameter_metrics = (
        experiment_metrics.group_by("parameter_label")
        .agg(
            [
                pl.len().alias("experiments"),
                pl.mean("precision").alias("precision"),
                pl.mean("recall").alias("recall"),
                pl.mean("accuracy").alias("accuracy"),
                pl.mean("f1_score").alias("f1_score"),
            ]
        )
        .rename({"parameter_label": "parameter"})
    )

    metrics_long = (
        parameter_metrics.unpivot(
            index=["parameter", "experiments"],
            on=["precision", "recall", "accuracy", "f1_score"],
            variable_name="metric",
            value_name="value",
        )
        .with_columns(
            pl.col("parameter")
            .map_elements(lambda label: order_map.get(label, 999), return_dtype=pl.Int64)
            .alias("_order")
        )
        .sort(["_order", "metric"])
        .drop("_order")
    )
    return bin_size, confidence_summary, metrics_long


@app.cell
def _(df, mo):
    session_ids = sorted(df.get_column("session_id").unique().to_list())
    session_selector = mo.ui.dropdown(
        session_ids,
        value=session_ids[0] if session_ids else None,
        label="Session ID",
    )
    return (session_selector,)


@app.cell
def _(df, mo, pl, session_selector):
    if session_selector.value is None:
        experiment_selector = mo.ui.dropdown([], label="Experiment ID")
    else:
        experiments = (
            df.filter(pl.col("session_id") == session_selector.value)
            .get_column("experiment_id")
            .unique()
            .to_list()
        )
        experiments = sorted(experiments)
        experiment_selector = mo.ui.dropdown(
            experiments,
            value=experiments[0] if experiments else None,
            label="Experiment ID",
        )
    return (experiment_selector,)


@app.cell
def _(alt, bin_size, confidence_summary):
    confidence_chart_df = confidence_summary.to_pandas()
    parameter_chart = (
        alt.Chart(confidence_chart_df)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "distance_bin:Q",
                title=f"Distance (binned every {bin_size} m)",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y("mean_confidence:Q", title="Mean confidence"),
            color=alt.Color("parameter:N", title="Parameter"),
            tooltip=[
                alt.Tooltip("parameter:N", title="Parameter"),
                alt.Tooltip("distance_bin:Q", title="Distance bin (m)"),
                alt.Tooltip("mean_confidence:Q", title="Mean confidence", format=".3f"),
                alt.Tooltip("std_confidence:Q", title="Confidence std", format=".3f"),
                alt.Tooltip("detections:Q", title="Detections"),
            ],
        )
        .properties(title="Confidence vs. distance by parameter", height=400)
    )
    return (parameter_chart,)


@app.cell
def _(mo, parameter_chart):
    conf_chart_desc = mo.md(
        """
        ### Confidence vs. distance
        Each line represents a parameter configuration. Hover to inspect the mean confidence, standard deviation, and detection counts inside each distance bucket.
        """
    )

    mo.vstack([conf_chart_desc, parameter_chart])
    return


@app.cell
def _(metrics_chart, mo):
    desc = mo.md(
        """
        ### Detection metrics by parameter
        Bars show average precision, recall, accuracy, and F1 aggregated across experiments for the selected route/label slice. Use the tooltip to see exact values and contributing experiment counts.
        """
    )

    mo.vstack([desc,metrics_chart], align="center")
    return


@app.cell
def _(ROSBAG_DIR, mo):
    rosbag_path_input = mo.ui.file_browser(
        initial_path=str(ROSBAG_DIR),
        selection_mode="directory",
        label="Select rosbag directory"
    )
    topic_input = mo.ui.text(
        value="/sensing/camera/camera0/image_rect_color_attack",
        label="Image topic",
        full_width=True
    )
    fps_input = mo.ui.number(value=10.0, start=1.0, stop=60.0, step=1.0, label="FPS")
    extract_button = mo.ui.run_button(label="Extract video from rosbag")

    mo.hstack(
        [
            mo.vstack([
                mo.md(
                    """
                    ### Rosbag to Video Extractor
                    - Select the rosbag directory
                    - Specify the image topic to extract
                    - Set the output video FPS
                    - Press **Extract video from rosbag** to create the video
                    """
                )
            ]),
            mo.vstack([
                rosbag_path_input,
                topic_input,
                fps_input,
                extract_button
            ], align="end")
        ],
        align="start"
    )
    return extract_button, fps_input, rosbag_path_input, topic_input


@app.cell
def _(Path, VIDEO_DIR, extract_button, fps_input, mo, rosbag_path_input, topic_input):
    import cv2
    import numpy as np
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import get_typestore, Stores

    def extract_images_to_video(bag_path, topic, output_path, fps):
        """Extract images from a rosbag topic and create a video."""
        bag_path = Path(bag_path)
        if not bag_path.exists():
            return f"Bag path not found: {bag_path}"

        typestore = get_typestore(Stores.ROS2_HUMBLE)
        frames = []

        # Extract frames
        with Reader(bag_path) as reader:
            for conn, timestamp, rawdata in reader.messages():
                if conn.topic == topic:
                    msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
                    if msg.encoding == "rgb8":
                        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    elif msg.encoding == "bgr8":
                        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
                    elif msg.encoding == "bgra8":
                        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 4)
                        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                    else:
                        continue
                    frames.append(img)

        if not frames:
            return f"No frames extracted from topic: {topic}"

        # Write video
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        for frame in frames:
            out.write(frame)
        out.release()

        return f"Video saved: {output_path} ({len(frames)} frames, {len(frames)/fps:.1f}s)"

    if not extract_button.value:
        extract_status = mo.md("Configure settings and click **Extract video from rosbag**.")
        extracted_video_path = ""
    else:
        selected_dirs = rosbag_path_input.value
        if not selected_dirs:
            extract_status = mo.md("⚠️ Please select a rosbag directory.")
            extracted_video_path = ""
        else:
            bag_path = str(selected_dirs[0].path)
            if not Path(bag_path).exists():
                extract_status = mo.md(f"⚠️ Rosbag not found: `{bag_path}`")
                extracted_video_path = ""
            else:
                VIDEO_DIR.mkdir(parents=True, exist_ok=True)
                bag_name = Path(bag_path).name
                extracted_video_path = str(VIDEO_DIR / f"{bag_name}.mp4")
                with mo.status.spinner("Extracting video from rosbag..."):
                    result = extract_images_to_video(
                        bag_path, topic_input.value, extracted_video_path, fps_input.value
                    )
                extract_status = mo.md(f"✅ {result}")

    extract_status
    return (extracted_video_path,)


@app.cell
def _(MODEL_PATH, VIDEO_DIR, mo):

    cam_methods = [
        "gradcam",
        "guided_gradcam",
        "integrated_gradients",
        "occlusion",
        "gradient_shap",
        "deeplift_shap",
        "lime",
        "attention",
        "none",
    ]

    cam_selector = mo.ui.dropdown(cam_methods, value="gradcam", label="XAI method")
    model_path_input = mo.ui.text(
        value=MODEL_PATH, label="YOLO weights", full_width=True
    )
    video_path_input = mo.ui.file_browser(
        initial_path=str(VIDEO_DIR),
        filetypes=[".mp4", ".avi", ".mov"],
        label="Select video"
    )
    draw_boxes_toggle = mo.ui.switch(value=False, label="Draw bounding boxes")
    render_button = mo.ui.run_button(label="Generate XAI video")

    mo.hstack(
        [
            mo.vstack([
            mo.md(
                """
                ### XAI video renderer
                - Enter the path to your video file
                - Confirm the YOLO checkpoint path
                - Pick an attribution method
                - Press the **Generate XAI video** button to write the processed clip into `xai_videos/`.
                """
            )]),

            mo.vstack([
                video_path_input,
                model_path_input,
                cam_selector,
                draw_boxes_toggle,
                render_button
            ], align="end")
        ],
        align="start"
    )
    return cam_selector, draw_boxes_toggle, model_path_input, render_button, video_path_input


@app.cell
def _(Path, mo, video_path_input):
    selected_files = video_path_input.value

    if not selected_files:
        video_path = ""
        message = mo.md("Select a video file above.")
    else:
        video_path = str(selected_files[0].path)
        if Path(video_path).exists():
            message = mo.md(f"🎥 Using video `{video_path}`")
        else:
            message = mo.md(f"⚠️ Video not found at `{video_path}`")

    message
    return (video_path,)


@app.cell
def _(alt, metrics_long):
    metrics_chart_df = metrics_long.to_pandas()
    metrics_chart = (
        alt.Chart(metrics_chart_df)
        .mark_bar()
        .encode(
            x=alt.X("parameter:N", title="Parameter", sort=None),
            xOffset=alt.XOffset("metric:N"),
            y=alt.Y("value:Q", title="Metric value", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", title="Metric"),
            tooltip=[
                alt.Tooltip("parameter:N", title="Parameter"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("value:Q", title="Value", format=".3f"),
                alt.Tooltip("experiments:Q", title="Runs contributing"),
            ],
        )
        .properties(title="Detection metrics by parameter", width=500, height=400)
    )
    return (metrics_chart,)


@app.cell
def _(
    Path,
    XAI_OUTPUT_DIR,
    cam_selector,
    draw_boxes_toggle,
    mo,
    model_path_input,
    render_button,
    video_path,
):

    if not render_button.value:
        status = mo.md("Enter a video path and click **Generate XAI video**.")
        video_component = mo.md("")
    else:
        model_path = model_path_input.value.strip()
        cam_val = cam_selector.value

        output_directory = XAI_OUTPUT_DIR
        output_directory.mkdir(parents=True, exist_ok=True)
        input_stem = Path(video_path).stem
        output_stem = output_directory / f"{input_stem}.mp4"
        output_path = str(output_stem)

        if not video_path:
            status = mo.md("⚠️ Please provide a video path.")
            video_component = mo.md("")
        elif not Path(video_path).exists():
            status = mo.md(f"⚠️ Video not found at `{video_path}`.")
            video_component = mo.md("")
        else:
            try:
                from scripts.gradcam_video import process_video

                def _progress_factory(total_frames: int):
                    return mo.status.progress_bar(
                        total=total_frames,
                        title=f"Rendering {cam_val} video",
                        subtitle=f"{Path(video_path).name} · {total_frames} frames",
                        completion_title="Rendering complete",
                        completion_subtitle=f"Processed {total_frames} frames",
                        remove_on_exit=False,
                    )

                process_video(
                    video_path=video_path,
                    model_path=model_path,
                    output_path=output_path,
                    display=False,
                    cam_method=cam_selector.value,
                    draw_boxes=draw_boxes_toggle.value,
                    progress_factory=_progress_factory,
                )
                final_path = output_stem.with_name(
                    f"{output_stem.stem}-{cam_val}{output_stem.suffix}"
                )
                # Re-encode with ffmpeg for browser compatibility
                import subprocess
                temp_path = str(final_path) + ".temp.mp4"
                import shutil
                shutil.move(str(final_path), temp_path)
                subprocess.run([
                    "ffmpeg", "-y", "-i", temp_path,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                    str(final_path)
                ], capture_output=True)
                Path(temp_path).unlink(missing_ok=True)

                status = mo.md(f"✅ XAI video saved to `{final_path}`")
                try:
                    with open(final_path, "rb") as f:
                        video_data = f.read()
                    video_component = mo.video(src=video_data)
                except Exception as embed_err:
                    video_component = mo.md(
                        f"Video generated, but embedding failed: `{embed_err}`"
                    )
            except Exception as exc:
                status = mo.md(f"❌ Error while generating video: `{exc}`")
                video_component = mo.md("")
    return status, video_component


@app.cell
def _(mo, status, video_component):
    video_desc = mo.md(
                    """
                ### XAI video
                The heatmap video will be displayed below
                """
    )
    mo.vstack([video_desc, status, video_component],align="center",justify="end")
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
