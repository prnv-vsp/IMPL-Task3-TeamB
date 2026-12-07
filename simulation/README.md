# Simulation

The app drives the robot through a pylibfranka-like interface (as in the erasing assignment), so the same code runs
on the simulator and on the FR3. The simulation needs: the FR3 with the pen extension (no gripper; camera on the
flange), the board, and the hole plate with its 21 mm hole as a collision object, so contacts of the pen with the
hole edge show up.
