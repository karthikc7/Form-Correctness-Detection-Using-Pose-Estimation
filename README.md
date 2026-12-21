# Bicep curl form analysis

Measure left and right elbow angles from an MP4, count repetitions independently, and inspect the result frame by frame. This Python project began as a Smartan.AI internship task.

**[Watch or download the annotated demo](data/output/annotated_bicep_curl.mp4)** · [Inspect example metrics](data/output/bicep_curl_metrics.csv) · [Contribute](CONTRIBUTING.md)

## Run the sample

Use Python 3.11 from the repository root. Create an isolated environment first.

```sh
git clone https://github.com/karthikc7/Form-Correctness-Detection-Using-Pose-Estimation.git
cd Form-Correctness-Detection-Using-Pose-Estimation
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python src/main_bicep_curl.py
```

The default run reads `data/videos/sample_bicep_curl_04.mp4` and uses the bundled `yolov8n-pose.pt`. It replaces the example MP4 and CSV under `data/output/`. Close the CSV in Excel first. If it is locked, the program tries a file ending in `_run2.csv`.

### Analyse your own recording

Save a video as `curl.mp4` in the repository root. Run this from that directory to keep the examples intact.

```sh
python -c "import sys; sys.path.insert(0, 'src'); from main_bicep_curl import analyse_bicep_curl_video as run; run('curl.mp4', 'runs/curl.mp4', 'runs/curl.csv')"
```

## Read the results

Each row represents one frame. Use `time_sec` to locate the same moment in the annotated video.

| CSV fields | Interpretation |
| --- | --- |
| `left_elbow_angle`, `right_elbow_angle` | Mean elbow angle in degrees over up to nine valid observations. Empty when unavailable. |
| `left_rep_count`, `right_rep_count` | Running totals. After at least 35° of observed motion, flexion below 60° followed by extension above 150° adds one rep. |
| `active_side` | Side with the smaller available angle. Defaults to right when both are missing. |
| Per-side flags and messages | Range of motion, shoulder stability, elbow position and a wrist-position heuristic. A counted rep can still trigger feedback. |

[The video driver](src/main_bicep_curl.py) selects the largest initial detection and reuses its index. Use a single person with shoulders, elbows, wrists and hips visible. Detection order can change between frames. The [evaluator](src/pose_utils.py) uses 2D geometry, so camera angle and occlusion affect results. These heuristics have no clinical validation.

## Development

Run `python -m unittest discover -s tests -v`. The tests exercise geometry, rep counting and video/CSV export using synthetic input. The export test substitutes an empty detector and requires no model download.

See [changes](CHANGELOG.md) and the [contribution guide](CONTRIBUTING.md).

## License

Project code is licensed under [GNU AGPL-3.0-only](LICENSE). The bundled YOLOv8 pose model comes from [Ultralytics](https://www.ultralytics.com/license). Third-party components retain their own terms. The code license does not grant separate rights to the recordings or depicted people.
