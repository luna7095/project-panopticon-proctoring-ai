# project-panopticon-proctoring-ai
🛡️ Intelligent Exam Proctoring Pipeline using Time-Series Classification, Asynchronous Log Merging, and Ethical Decision Threshold Tuning.
Project Panopticon: Intelligent Exam Proctoring AI

EduGuard AI — Machine Learning Division (Capstone Project)

An end-to-end, ethical time-series Machine Learning pipeline that identifies sustained academic dishonesty during online exams while minimizing false accusations against innocent students.

Key Objectives & Solved Challenges

Asynchronous Merge (pd.merge_asof) — Aligns 1-second video telemetry (video_telemetry.csv) with event-driven computer logs (system_events.csv) without losing timeline integrity.

Dropped Frame Imputation — Uses forward-filling (ffill) for eye_gaze_angle, linear interpolation for audio_db, and zero-filling for sparse event/label columns.

Rolling Window Feature Engineering — Computes 10-second rolling windows (gaze_rolling_10s mean and audio_rolling_10s max) to filter out sneezes, coughs, and brief glances.

Class-Balanced Modeling — Trains a RandomForestClassifier with class_weight='balanced' to handle heavy class imbalance.

Ethical Decision Threshold (p >= 0.90) — Shifts the classification threshold from the default 0.50 to 0.90 using predict_proba() to prioritize precision and protect innocent students.

Repository Contents

Project_Panopticon.ipynb — Complete executable Jupyter Notebook.

project_panopticon_report.pdf — Technical report documenting methodology, code, and executive recommendation.

video_telemetry.csv — Continuous 1-second eye-gaze and audio telemetry.

system_events.csv — Asynchronous tab-switch and system event logs.

Quickstart

pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Project_Panopticon.ipynb


Final Recommendation

Status: GO — Deploy EduGuard AI with the strict 90% probability threshold (p >= 0.90) and human-in-the-loop review for flagged sessions.
