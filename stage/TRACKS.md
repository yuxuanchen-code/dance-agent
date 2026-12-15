# Avatar motion

The viewer replays 25 motion sequences at 30 frames per second. Each sequence lasts 20 seconds. A repeats one recording across tracks. B and C1 each have ten sequences, and E08–E11 have a second prompt C2.

## Fixed playback

The [source record](../scoring/baseline_A.json) identifies the AIST++ recording and its checksum. We sample every second frame in the 60 fps interval [60, 1260). The 22 local SMPL rotations use Y-up coordinates and quaternions in (x, y, z, w) order. We choose consistent quaternion signs between frames. We convert root positions to (x, z, −y), subtract the mean horizontal position and apply a single ground calibration.

The maximum forward-kinematics error on the original skeleton is under 0.01 mm after rounding. The avatar has its own body proportions.

## Retrieved motion

For B, C1 and C2, we convert EDGE rotations to local quaternions. The three dancers share a camera orientation. We compute the scores from the original 24-joint positions in the scoring folder.

## Skeleton view

The viewer projects all 24 joints from the original seed 42 motion arrays. It centers the camera on the pelvis horizontally and uses the same scale for all three dancers. The displayed pose interpolates between consecutive frames. The source label follows the 30 fps anchor mask. The fixed recording has its own label. The original skeleton MP4 files remain available under Export.
