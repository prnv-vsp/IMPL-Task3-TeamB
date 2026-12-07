# Hole calibration

Output for the app: `rcmdraw/config/hole_calibration.local.yaml` (this PC, not tracked; the UI's Hole tab writes it) (proposal, to agree on):

```yaml
centre_base_m: [x, y, z]        # hole centre c in the robot base frame: centre of the narrowest
                                # section (our plate: the bottom face, Ø21; the top edge is rounded R5)
plate_normal_base: [nx, ny, nz] # unit vector, up
uncertainty_mm: 1.0             # how far the true centre may be from centre_base_m
source: "..."                   # method and date
```
