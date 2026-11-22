import math
import numpy as np

# from collections.abc import Generator
# from numpy.typing import ArrayLike


class Ray:
    def __init__(self, origin, direction):
        if len(origin) != len(direction):
            raise ValueError("Ray `origin` and `direction` must have the same dimensions")

        self.dimensions = len(origin)
        self.origin = np.array(origin)
        self.direction = np.array(direction)

    @classmethod
    def from_endpoints(cls, start, end):
        direction = np.array(end) - np.array(start)
        return cls(start, direction)

    def at_param(self, t):
        return self.origin + (self.direction * t)


class Grid:
    def __init__(self, min_bound, max_bound, shape):
        if not (len(min_bound) == len(max_bound) == len(shape)):
            raise ValueError("Grid bounds and shape must have the same dimensions.")

        self.dimensions = len(min_bound)
        self.min_bound = np.array(min_bound)
        self.max_bound = np.array(max_bound)
        self.shape = np.array(shape)
        self.size = self.max_bound - self.min_bound
        self.voxel_size = self.size / self.shape


def ray_grid_intersection(ray: Ray, grid: Grid, t0, t1) -> tuple | None:
    """
    Returns the two parameter values at which `ray` intersects `grid`.
    If `ray` does not intersect `grid`, then `None` is returned.
    """
    if ray.dimensions != grid.dimensions:
        raise ValueError("Dimensions of `ray` and `grid` must be the same.")

    t_min = None
    t_max = None

    for i in range(ray.dimensions):
        if ray.direction[i] >= 0:   # Moving in the positive [i] direction
            t_i_min = (grid.min_bound[i] - ray.origin[i]) / ray.direction[i]
            t_i_max = (grid.max_bound[i] - ray.origin[i]) / ray.direction[i]
        else:                       # Moving in the negative [i] direction
            t_i_min = (grid.max_bound[i] - ray.origin[i]) / ray.direction[i]
            t_i_max = (grid.min_bound[i] - ray.origin[i]) / ray.direction[i]

        # For the second and subsequent iterations, check to see if the
        # ray remains outside the grid and (if not) update t_min and
        # t_max based on their previous values and the current values
        # of t_i_min and t_i_max.
        if (t_min is not None) and (t_max is not None):
            if (t_min > t_i_max) or (t_max < t_i_min):
                # The ray does not intersect the grid.
                return None
            t_min = max(t_min, t_i_min)
            t_max = min(t_max, t_i_max)
        else:
            t_min = t_i_min
            t_max = t_i_max

    # If the intersections of the ray with the grid are in fact within
    # the given limits (`t0`, `t1`) of the parameter (`t`, see class
    # `Ray`), then return the parameter values of the intersections
    # (`t_min`, `t_max`).
    if (t_min < t1) and (t_max > t0):
        return t_min, t_max
    return None


def traversal_algorithm(ray: Ray, grid: Grid, t0, t1):
    intersections = ray_grid_intersection(ray, grid, t0, t1)
    if intersections is None:
        return

    dimensions = ray.dimensions

    t_min, t_max = intersections

    t_min = max(t_min, t0)
    t_max = min(t_max, t1)
    ray_start_point = ray.at_param(t_min)
    ray_end_point = ray.at_param(t_max)

    step = np.zeros(dimensions)
    t_delta = np.zeros(dimensions)
    t_max_i = np.zeros(dimensions)
    current_voxel_indices = np.zeros(dimensions, int)
    end_voxel_indices = np.zeros(dimensions, int)

    # Initialize the parameters of the traversal for each dimension.
    for i in range(dimensions):
        # One is subtracted from the current index for zero-indexing
        current_voxel_indices[i] = max(1, math.ceil((ray_start_point[i] - grid.min_bound[i])) / grid.voxel_size[i])
        end_voxel_indices[i] = max(1, math.ceil((ray_end_point[i] - grid.min_bound[i])) / grid.voxel_size[i])

        if ray.direction[i] > 0:
            step[i] = 1
            t_delta[i] = grid.voxel_size[i] / ray.direction[i]
            t_max_i[i] = t_min + (grid.min_bound[i] + (current_voxel_indices[i] * grid.voxel_size[i]) - ray_start_point[i]) / ray.direction[i]

        elif ray.direction[i] < 0:
            step[i] = -1
            t_delta[i] = grid.voxel_size[i] / (-ray.direction[i])
            prev_voxel_index_i = current_voxel_indices[i] - 1
            t_max_i[i] = t_min + (grid.min_bound[i] + (prev_voxel_index_i * grid.voxel_size[i]) - ray_start_point[i]) / ray.direction[i]

        else:
            step[i] = 0
            t_delta[i] = t_max
            t_max_i[i] = t_max

    # Adjust voxel indices for zero indexing.
    current_voxel_indices -= 1
    end_voxel_indices -= 1

    # Yield the indices of the first voxel.
    yield tuple(current_voxel_indices.tolist())

    # Iterate until all current indices match the end indices.
    while np.any(current_voxel_indices != end_voxel_indices):
        # Find the minimum value of `t_max_i`. The dimension(s) where
        # this occurs is (or are) the next voxel index (or indices) to
        # increment.
        min_t_max = np.min(t_max_i)
        indices_to_increment = np.argwhere(t_max_i == min_t_max)[0]

        for index in indices_to_increment:
            current_voxel_indices[index] += step[index]
            t_max_i[index] += t_delta[index]
            yield tuple(current_voxel_indices.tolist())


def traverse_between_points(start, end, grid_shape, grid_lower_bound=(0, 0), grid_upper_bound=None):
    ray = Ray.from_endpoints(start, end)

    # If `grid_upper_bound` is `None`, then assume that each voxel has a unit size.
    if grid_upper_bound is None:
        grid_upper_bound = np.array(grid_lower_bound) + grid_shape

    grid = Grid(grid_lower_bound, grid_upper_bound, grid_shape)

    yield from traversal_algorithm(ray, grid, 0, 1)


def test_traversal_alg():
    ray = Ray([6, 2.9], [-6, -2.4])
    grid = Grid([0, 0], [5, 5], [5, 5])
    t0 = 0
    t1 = 1

    print(list(traversal_algorithm(ray, grid, t0, t1)))
    print(list(traverse_between_points( (6, 2.9), (0.5, 0.5),(5, 5))))


if __name__ == '__main__':
    test_traversal_alg()
