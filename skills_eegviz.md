For EEG visualization project, set the working directory to ~/Library/CloudStorage/Box-Box/EEG Research - Shared Drive/Scripts/eeg_viz

## Instructions for running

1. Run python codes under a proper virtual environment. (e.g., pyllm)
2. Install necessary packages:
pip install -r requirements.txt

3. Enter working directory for codes: eeg_viz, 
python main.py  # desktop GUI — two patients side by side
python web_server.py # web GUI  — open http://127.0.0.1:8000

Subject create, update, and delete require admin credentials from environment
variables. Set `ADMIN_USERNAME` and `ADMIN_PASSWORD` in the Render environment
and in the local environment before starting the app. Do not put credentials in
`config.yaml` or commit them to source control. The browser uses a session that
expires after eight hours; the desktop app stays authenticated until it exits.

Local EDF processing is optional. If desired, run the local processor in a
second terminal:

```powershell
.\.venv\Scripts\python.exe .\local_processor_server.py
```

Copy its startup token into the web app's **Local Processor** settings. With
local processing configured, EDF files are processed on the user's computer
and only subject information and computed metrics are sent to the web server.
Without it, the web server processes the uploaded EDF files in a temporary
directory and deletes those temporary files after the operation completes,
including on processing errors. EDF files are never retained as subject
recordings. For a custom web domain, set
`EEGVIZ_ALLOWED_ORIGINS` to the exact web origin before starting the processor.

## Persistent database on Render

Render's default service filesystem is ephemeral. To keep uploaded subjects
across service restarts and deploys, attach a persistent disk to the web service
in Render with a mount path such as `/var/data`, then set this service
environment variable:

```text
EEGVIZ_DATABASE_FILE=/var/data/eeg.sqlite3
```

On startup, if the configured database file already exists and the persistent
database does not, the app copies the existing SQLite database to the persistent
disk before opening it. This is a one-time migration and leaves the original
database untouched. The database must reside on the mounted disk; setting the
environment variable alone does not make an ephemeral path persistent.

## Code Structure

`web_server.py` serves `web/index.html` and stores subject metadata and computed
metrics in SQLite. The page sends EDF files to `local_processor_server.py`, which
uses the same `edf_processor.py` pipeline and returns metrics to the browser.
The browser then sends only metadata and metrics to the web server.

## Task Instructions
create a config.yaml file to contain all possible running parameters such as directory path for raw EEG data, csv or excel files for visualization, etc. main.py reads the config parameters and pass to other modules when needed

Task 1: modify the current python script main.py so it contains a variable for setting the directory path for all needed data files for visualization purpose.

Task 2: add a little triangle at the 90 degree direction and on top of the outside big circle to indicate a nose, put two small half circles at the both sides of the outside circle to indicate the positions of two ears

Task 3: extend the functionality of the GUI interface. write python functions or modules so that they can later work at back-end, and called by front-end web browser based GUI.

Add function to display two patients' EEG side by side, the two patients can be picked from the drop-down manual.

Task 4: generate a plot similar to the image front_central_delta_left_vs_right.png in ./image_sample directory for AA and AA-post using the dynamically calculated "Average: Typically Developing (TD)" as the control value. Put the plot in a new choice tab in the GUI.

Added "- name: "Left Temporal-Central"
pairs: ["C3-T3", "C3-T5", "CZ-T3", "CZ-T5"]
- name: "Right Temporal-Central"
pairs: ["C4-T4", "C4-T6", "CZ-T4", "CZ-T6"]" to config.yaml, display plots for these two groups in the GUI

Make the legend of the plot to be the label of chosen data in the drop-down box, instead of a fixed legend of "Non-ADA Control", make the other legends dynamically consistent with the data plotted.  Also, use color green for Post-ETS, color red for Pre-ETS.
