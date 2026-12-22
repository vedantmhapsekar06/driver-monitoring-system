"""MediaPipe Face Mesh landmark indices used by the monitor.

"Left"/"right" refer to the *driver's* left and right (the image is mirrored
relative to the driver). Iris indices 468-477 exist only when iris refinement
is enabled.
"""

# Six-point eye contours ordered p1..p6 for the Eye Aspect Ratio
# (Soukupova & Cech, 2016): p1/p4 are the corners, p2,p3 upper lid, p6,p5 lower lid.
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)

# Full eye contours (for drawing / CNN crops).
RIGHT_EYE_CONTOUR = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
LEFT_EYE_CONTOUR = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)

# Eye geometry for gaze: corners and upper/lower lid mid-points.
RIGHT_EYE_CORNERS = (33, 133)     # outer, inner
LEFT_EYE_CORNERS = (263, 362)     # outer, inner
RIGHT_EYE_LIDS = (159, 145)       # upper, lower
LEFT_EYE_LIDS = (386, 374)

RIGHT_IRIS = (468, 469, 470, 471, 472)  # centre first
LEFT_IRIS = (473, 474, 475, 476, 477)

# Inner lip points for the Mouth Aspect Ratio.
MOUTH_CORNERS = (78, 308)
MOUTH_VERTICAL_PAIRS = ((82, 87), (13, 14), (312, 317))
INNER_LIPS = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
              324, 318, 402, 317, 14, 87, 178, 88, 95)

# Landmarks for solvePnP head pose, matched with a generic 3D face model.
POSE_LANDMARKS = (1, 152, 263, 33, 291, 61)  # nose tip, chin, eye corners, mouth corners

FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
             379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
             234, 127, 162, 21, 54, 103, 67, 109)
