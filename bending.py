# Orthopedic Plate Bending Pipeline for Pelvis Fracture
# Full Pipeline Code
import numpy as np
import trimesh
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# -------------------- STEP 1: Load 3D Models --------------------
# Load pelvis bone STL and straight plate STL
pelvis_mesh = trimesh.load_mesh('pelvis.stl')
plate_mesh = trimesh.load_mesh('plate.stl')

# -------------------- STEP 2: Extract features from 3D surface --------------------

# Sample points along plate length (we assume it's aligned along X-axis)
sample_points = np.linspace(plate_mesh.bounds[0][0], plate_mesh.bounds[1][0], 50)

features = []
for x in sample_points:
    point_on_plate = np.array([
        x,
        (plate_mesh.bounds[0][1] + plate_mesh.bounds[1][1]) / 2,
        (plate_mesh.bounds[0][2] + plate_mesh.bounds[1][2]) / 2
    ])

    # Find closest point on pelvis bone
    closest_point, distance, _ = pelvis_mesh.nearest.on_surface([point_on_plate])

    # Calculate local curvature estimate: deviation of nearby normals
    face_id = pelvis_mesh.kdtree.query(closest_point)[1]
    normal = pelvis_mesh.face_normals[face_id]
    curvature = np.linalg.norm(normal)  # crude estimate of local curvature

    features.append([x, curvature, distance])

features = np.array(features)
X = features[:, 1:]  # we use curvature and distance as features

# -------------------- STEP 3: Simulate training data --------------------
# NOTE: Replace this part with real labeled clinical data in real-world usage

# Fake bending angle formula for demo purposes
bend_angles = 2.5 * features[:, 1] * (10 - features[:, 2]) + np.random.normal(0, 1, len(features))

# Split for model training
X_train, X_test, y_train, y_test = train_test_split(X, bend_angles, test_size=0.2, random_state=42)

# Train ML model
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------- STEP 4: Predict bending angles --------------------
predicted_bends = model.predict(X)

# -------------------- STEP 5: Output Bending Instructions --------------------
print("\nBending Instructions (Position, Bend Angle):\n")
for i in range(len(sample_points)):
    print(f"Position {sample_points[i]:.1f} mm: Bend Angle {predicted_bends[i]:.2f}°")

# -------------------- STEP 6: Visualization --------------------
plt.plot(sample_points, predicted_bends, marker='o')
plt.xlabel("Position along plate (mm)")
plt.ylabel("Predicted Bend Angle (degrees)")
plt.title("Predicted Bending Plan for Pelvis Plate")
plt.grid()
plt.show()
