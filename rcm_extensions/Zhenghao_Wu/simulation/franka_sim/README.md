# franka_sim: pylibfranka on the MuJoCo sim

`pylibfranka.py` has the parts of the pylibfranka API that rcmdraw's robot jobs use (Robot, read_once, set_EE,
set_cartesian_impedance, start_joint_position_control, start_cartesian_pose_control, JointPositions,
CartesianPose, ...), on the sim of this folder's parent (`sim_model.build_model`). The FR3's own joint and Cartesian
impedance controllers are emulated in torque; O_F_ext_hat_K is the exact contact force on the tool.

The app uses it when the robot IP is `sim` (rcmdraw/rcmdraw/robot/process.py puts this folder first on PYTHONPATH).
By hand:

```bash
PYTHONPATH=simulation/franka_sim python -c "import pylibfranka; r = pylibfranka.Robot('sim'); print(r.read_once().q)"
```

Environment: `SIM_VIEW=0` (no viewer), `SIM_TIP` (flange -> tip, m), `SIM_STATE` (joints kept between jobs),
`SIM_RESET=1` (start above the hole), `SIM_DEBUG=1` (print the tool's contacts). See the module docstring.
