# Tianji arm source record

## Arm controller adaptations

The six modules below adapt the engineering team's `robot-bridge-main` working tree on branch `dev` at `2afdfcd8fc2c9fea18de387bf0260e47c9061057`. The table identifies the source bytes used on 2026-12-03.

The rights holders authorized public redistribution of these six adapted modules under Apache-2.0, with no additional attribution requirements.

All source names below are relative to `robot_bridge/robot/controllers/marvin/` in that checkout.

| Adapted module | Source module | Source SHA-256 | Source relative to Git HEAD | Behavior retained |
|---|---|---|---|---|
| `arm.py` | `arm_worker.py` | `5e2d9af528e28b4a18f3aff764776178a6ff7de85e25741b9cc1ae25ab12fbb3` | locally modified | Dual-arm lifecycle, pose solving, NSP history, failure holds and command selection |
| `_batch.py` | `sdk_batch.py` | `92e8b61ebac0bcf59ef27eb88352a2d1ba22a84bd64e5adfd9f64f23657ed6e0` | matches | ctypes batch ABI and NumPy buffers |
| `_control.py` | `arm_sdk.py` | `c8bda002d1fc0b889641cb2ada14a00fac0752de299fcb296c036435c537eff5` | locally modified | Arm configuration, vendor transactions, mode acknowledgement and feedback |
| `_kinematics.py` | `kinematics.py` | `495dfeb4bc9da3ea1607ce51d8a1ef7f23f0c678e1040f43e505578cc8e623cd` | locally modified | CCS-680 setup, tool and world frames, scalar and batch FK/IK |
| `_nsp.py` | `nsp_selection.py` | `7482dbd24cbc1e45739fad8f3acca6592c3e81b7e556bd2cb2b2a294c1358eb7` | locally modified | Null-space candidate search and continuity scoring |
| `_types.py` | `types.py` | `16d9e069ff4df2f1c49d811c7061c609f6333a95ec3efedc57f68c1172330679` | matches | Pose transforms and typed feedback and IK results |

The native port separates reading feedback from entering impedance mode, adds per-arm frame-age checks and passive disconnect, loads SDK modules from an explicit directory, and removes the server, queue, and trace dependencies. The hardware loader in `_sdk.py` was written for this integration.

## External runtime components

The stock Marvin control and kinematics SDK was sourced from commit `67d1f796be2490282331e89b20cf24ebe800a8a2`. Its root `LICENSE` is Apache-2.0 with the notice `Copyright 2025 上海孚晞科技有限公司`. Keep the supplied license and applicable attribution with copies of those SDK components, and identify local modifications. The deployed batch kinematics extension adds team code beyond that stock revision. Its source and binary hashes belong with the private runtime bundle.

The DAS runtime has a separate MIT license, supplied in `thirdparty/marvin/das_sdk/LICENSE` of the source checkout, with the notice `Copyright (c) 2026 genrobot.ai`. Keep its full license text with copies of that runtime. The two vendor licenses apply to their respective upstream components. The table above records separate team code.
