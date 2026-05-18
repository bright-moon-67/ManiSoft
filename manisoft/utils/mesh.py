import math

import numpy as np

from ..arguments import BBOX, Vector3D


def get_extents(obj_path: str) -> tuple[float, float, float]:

    vertices = []

    with open(obj_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('v '):
                parts = line.split()
                if len(parts) < 4:
                    continue
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3])
                vertices.append([x, y, z])

    if not vertices:
        raise ValueError(
            f"No vertex data found in OBJ file {obj_path} (please check the file format)"
        )

    vertices_np = np.array(vertices, dtype=np.float32)

    min_coords = vertices_np.min(axis=0)
    max_coords = vertices_np.max(axis=0)

    return (
        max_coords[0] - min_coords[0],
        max_coords[1] - min_coords[1],
        max_coords[2] - min_coords[2],
    )


def get_xy_bbox_by_extents(
    extents: tuple[float, float, float],
    position: list[float],
    angle: float,
    scale: list[float],
) -> BBOX:
    extents = [-j if j < 0 else i * j for i, j in zip(extents, scale)]
    wx = extents[0] / 2
    wy = extents[1] / 2

    theta = math.radians(angle)
    c = math.cos(theta)
    s = math.sin(theta)
    rotated_corners = [(wx * c - wy * s, wx * s + wy * c),
                       (-wx * c - wy * s, -wx * s + wy * c),
                       (-wx * c + wy * s, -wx * s - wy * c),
                       (wx * c + wy * s, wx * s - wy * c)]
    rotated_extents = [
        max(i[0]
            for i in rotated_corners) - min(i[0] for i in rotated_corners),
        max(i[1]
            for i in rotated_corners) - min(i[1] for i in rotated_corners)
    ]
    bbox_min = [i - j / 2 for i, j in zip(position, rotated_extents)]
    bbox_max = [i + j / 2 for i, j in zip(position, rotated_extents)]
    return [bbox_min, bbox_max]


def get_xyz_bbox_by_extents(
    extents: tuple[float, float, float],
    position: list[float],
    rotation: list[float],
    scale: list[float],
) -> BBOX:

    extents = [-j if j < 0 else i * j for i, j in zip(extents, scale)]
    wx = extents[0] / 2
    wy = extents[1] / 2
    wz = extents[2]
    local_corners = [(wx, wy, wz), (wx, wy, 0), (wx, -wy, wz), (wx, -wy, 0),
                     (-wx, wy, wz), (-wx, wy, 0), (-wx, -wy, wz),
                     (-wx, -wy, 0)]

    rx, ry, rz = rotation
    rx_rad, ry_rad, rz_rad = np.radians(rx), np.radians(ry), np.radians(rz)

    Rx = np.array([[1, 0, 0], [0, np.cos(rx_rad), -np.sin(rx_rad)],
                   [0, np.sin(rx_rad), np.cos(rx_rad)]])
    Ry = np.array([[np.cos(ry_rad), 0, np.sin(ry_rad)], [0, 1, 0],
                   [-np.sin(ry_rad), 0, np.cos(ry_rad)]])
    Rz = np.array([[np.cos(rz_rad), -np.sin(rz_rad), 0],
                   [np.sin(rz_rad), np.cos(rz_rad), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx

    pos = np.array(position)
    world_corners = []
    for corner in local_corners:
        rotated = (R @ np.array(corner).reshape(3, 1)).flatten()
        world_corners.append(rotated + pos)

    world_corners = np.array(world_corners)
    bbox_min = world_corners.min(axis=0).tolist()
    bbox_max = world_corners.max(axis=0).tolist()

    return [bbox_min, bbox_max]


def check_xy_overlap(bboxes: list[BBOX], bbox: BBOX, interval: float) -> bool:
    bbox_min1, bbox_max1 = bbox
    xmin1, ymin1 = bbox_min1
    xmax1, ymax1 = bbox_max1
    for b in bboxes:
        bbox_min2, bbox_max2 = b
        xmin2, ymin2 = bbox_min2
        xmax2, ymax2 = bbox_max2
        x_ok = (xmax1 + interval <= xmin2) or (xmax2 + interval <= xmin1)
        y_ok = (ymax1 + interval <= ymin2) or (ymax2 + interval <= ymin1)
        if not (x_ok or y_ok):
            return True
    return False


def check_xyz_overlap(bboxes: list[BBOX], bbox: BBOX, interval: float) -> bool:
    bbox_min1, bbox_max1 = bbox
    xmin1, ymin1, zmin1 = bbox_min1
    xmax1, ymax1, zmax1 = bbox_max1
    for b in bboxes:
        bbox_min2, bbox_max2 = b
        xmin2, ymin2, zmin2 = bbox_min2
        xmax2, ymax2, zmax2 = bbox_max2
        x_ok = (xmax1 + interval <= xmin2) or (xmax2 + interval <= xmin1)
        y_ok = (ymax1 + interval <= ymin2) or (ymax2 + interval <= ymin1)
        z_ok = (zmax1 + interval <= zmin2) or (zmax2 + interval <= zmin1)
        if not (x_ok or y_ok or z_ok):
            return True
    return False


def check_points_in(
    bbox: BBOX,
    points: list[Vector3D],
    interval: float,
) -> bool:
    bbox_min, bbox_max = bbox
    xmin, ymin, zmin = bbox_min
    xmax, ymax, zmax = bbox_max
    points = np.asarray(points)
    interval_sq = interval**2

    dx = np.maximum(xmin - points[:, 0], np.maximum(0.0, points[:, 0] - xmax))
    dy = np.maximum(ymin - points[:, 1], np.maximum(0.0, points[:, 1] - ymax))
    dz = np.maximum(zmin - points[:, 2], np.maximum(0.0, points[:, 2] - zmax))

    dist_sq = dx**2 + dy**2 + dz**2
    return np.any(dist_sq < interval_sq).item()
