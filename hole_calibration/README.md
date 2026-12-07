# Hole calibration

Output for the app: `rcmdraw/config/hole_calibration.local.yaml` (this PC, not tracked; the UI's Hole tab writes it) (proposal, to agree on):

```yaml
centre_base_m: [x, y, z]        # hole centre c in the robot base frame: centre of the narrowest
                                # section (our plate: the bottom face, Ø21; the top edge is rounded R5)
plate_normal_base: [nx, ny, nz] # unit vector, up
uncertainty_mm: 1.0             # how far the true centre may be from centre_base_m
source: "..."                   # method and date
```

Or relative to the board (the app turns it into the base frame with the board calibration; the plate is taken
parallel to the board unless `plate_normal_base` is given):

```yaml
centre_on_board_mm: middle      # the middle of the 4 markers (mean of their centres); or [x, y]: board mm from
                                # the top-left marker, x right, y down
height_above_board_mm: 220.0
```

`examples/test_no_stand.yaml`: a virtual hole 220 mm above the middle of the board, to test the drawing without
the stand. Load it in Calibration → Hole → Load from a file → "Use it for this session".
