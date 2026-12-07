# HighSim Annotated Highway Trajectory Dataset

This dataset is derived from the High-Granularity Highway Simulation (HighSIM) dataset, which contains vehicle trajectories extracted from high-resolution aerial videos recorded by helicopter along a segment of the I-75 highway. The data are sampled at 30 Hz, which allows driving behavior to be analysed frame by frame. This release adds one column to the complete original trajectory data: event-level anomaly labels produced by the proposed **Utility-enhanced GRU-AE-GMM** framework.

---

## Overview

| Property | Value |
|---|---|
| File | `HighSim_data_with_Anomaly.csv` (~974 MB, stored with Git LFS) |
| Total records | 7,568,647 |
| Total vehicles | 2,182 (2,020 cars, 162 trucks) |
| Unique frames | 68,701 |
| Frame ID range | 138,000 – 206,700 |
| Time span | 64,000 – 66,290 s after midnight (~38 min) |
| Lane numbers | 0 (off-ramp), 1–3 (mainline) |
| Sampling rate | 30 Hz |
| Anomalous events | 96 events on 91 vehicles |
| Anomalous frames | 23,311 (0.31 % of all records) |

Each row represents **one vehicle at one frame**. Multiple vehicles are present in each frame. All original HighSIM rows and values are kept unchanged; the only added column is `Anomaly`.

---

## Columns

| Column | Type | Description |
|---|---|---|
| `Vehicle_ID` | int | Unique vehicle identifier (IDs may not be continuous) |
| `Global_Time` | float | Time in seconds after 12:00:00 AM |
| `Frame_ID` | int | Frame number in the source video |
| `Local_X` | float | Lateral position of the vehicle centre (ft) |
| `Local_Y` | float | Longitudinal position of the vehicle centre along the road (ft) |
| `Global_X` | float | GPS coordinate of the vehicle (see the HighSIM data description) |
| `Global_Y` | float | GPS coordinate of the vehicle (see the HighSIM data description) |
| `Length` | int | Vehicle length (ft) |
| `Width` | int | Vehicle width (ft) |
| `Class` | int | Vehicle class (2 = car, 3 = truck) |
| `Speed` | float | Vehicle speed (ft/s), as provided by HighSIM |
| `Acceleration` | float | Vehicle acceleration (ft/s²), as provided by HighSIM |
| `Lane_Num` | int | Current lane number (0 = off-ramp; 1–3 = mainline lanes, lane 1 adjacent to the ramp) |
| `Preceding_Vehicle_ID` | int | Leading vehicle ID (−1 if there is no leader or it is out of view) |
| `Space_Headway` | float | Front-bumper-to-front-bumper distance to the leader (ft; −1 if there is no leader) |
| **`Anomaly`** | int | **Model-generated anomaly label (0 = normal, 1 = frame inside a confirmed anomalous driving event)** |

---

## What the labels mean

The labels mark **anomalous driving events**: driving that is statistically rare compared with peer vehicles of the same class under similar speed and traffic conditions. They do **not** assign fault to a driver. They are generated automatically by an unsupervised framework, not by manual annotation.

Labels are assigned to whole events, not to isolated frames. Every frame of a confirmed event has `Anomaly = 1`. Events last 1.9 – 26.3 s (median 7.0 s).

Threshold methods usually look only at extreme acceleration, braking or time-to-collision (TTC). This framework looks at four aspects of driving at once:

- speed deviation from surrounding traffic
- longitudinal control (acceleration / deceleration)
- lateral behavior and lane changing
- interaction risk with surrounding vehicles

It can therefore also flag compound abnormal behavior that a single kinematic threshold would miss.
