import numpy as np

from collections.abc import Generator
from numpy.typing import ArrayLike


def fast_voxel_traversal(
        ray_origin: ArrayLike,
        destination: ArrayLike,
        grid_shape: ArrayLike,
        # lower_grid_bound: ArrayLike,
) -> Generator[tuple]:
    # Assuming that the voxels have the size of units...

    # Cast pertinent parameters to NumPy arrays.
    ray_origin = np.array(ray_origin)
    destination = np.array(destination)
    grid_shape = np.array(grid_shape)
    # lower_grid_bound = np.array(lower_grid_bound)

    n = len(ray_origin)
    lower_grid_bound = np.zeros(n)  # Set this to zero until we generalize the function to handle origins outside the grid.

    # If the dimensions of the inputs do not match, raise an error.
    if (len(destination) != n) or (len(grid_shape) != n) or (len(lower_grid_bound) != n):
        raise ValueError("Dimensions do not agree: the lengths of the parameters must be the same")

    # TODO: Generalize the function to handle origins starting outside the grid.
    if np.any(ray_origin < 0) or np.any(grid_shape <= ray_origin):
        raise ValueError("Origin of the ray must start within the grid.")

    current_index = np.zeros(n, dtype=int)
    step = np.zeros(n, dtype=int)
    t_max = np.zeros(n, dtype=np.float64)
    t_delta = np.zeros(n, dtype=np.float64)

    # Parameterize our direction vector so that, when t == 1.0, we have
    # reached our destination.
    direction = destination - ray_origin
    t_final = 1.0

    # Find the origin of the ray with respect to the lower left of our grid.
    relative_origin = ray_origin - lower_grid_bound

    # For each dimension of the grid, make the appropriate calculations.
    for i in range(n):
        if direction[i] == 0:
            # If the ray does not change in the direction of dimension `i`, then check if
            # the `i` coordinate of the ray's origin (and therefore every
            # other point along the ray) actually lies within the
            # boundaries of the grid. If not, then we can end our algorithm
            # early because the ray does not ever intersect the grid.
            # Otherwise, set our current index at `i` appropriately.
            if (relative_origin[i] < 0) or (relative_origin[i] > grid_shape[i]):  # If outside the boundaries
                return  # Stop

            current_index[i] = int(np.floor(relative_origin[i]))

            step[i] = 0
            t_max[i] = float("inf")
            t_delta[i] = float("inf")

        else:
            if direction[i] > 0:
                step[i] = 1
                next_index_crossover = int(np.max([1, np.ceil(relative_origin[i])]))
                current_index[i] = next_index_crossover - 1

                # If the relative origin is equal to an index value,
                # then move to the next index to keep from counting the
                # same square twice.
                if next_index_crossover == relative_origin[i]:
                    next_index_crossover += step[i]

            else: # (direction[i] < 0, but not == 0)
                step[i] = -1
                next_index_crossover = int(np.min([grid_shape[i] - 1, np.floor(relative_origin[i])]))
                current_index[i] = next_index_crossover

            t_max[i] = (next_index_crossover - relative_origin[i]) / direction[i]
            t_delta[i] = step[i] / direction[i]
            # current_index[i] = next_index_crossover - step[i]

    yield tuple(current_index.tolist())  # Yield the first point.

    # While the ray is still in the grid and we have not reached the
    # goal, then keep producing coordinates of voxels.
    while True:
        min_t_max = t_max.min()
        if min_t_max > t_final:
            return  # We have reached the goal

        next_axes = np.where(t_max == min_t_max)   # The next axes along which to increment our `current_index`

        for i in next_axes:
            t_max[i] += t_delta[i]
            current_index[i] += step[i] # Increment to the next voxel.

        if np.any(current_index < 0) or np.any(grid_shape <= current_index):
            return  # We are outside the grid.

        yield tuple(current_index.tolist())


def fast_voxel_traversal_2d(
        ray_origin: np.ndarray,
        destination: np.ndarray,
        grid_shape: tuple,
        lower_grid_bound,
        # upper_grid_bound
) -> Generator[tuple[int, int]]:
    """This method is included for reference and education..."""
    # Assuming that the voxels have the size of units...
    # Assuming the two-dimensional case
    # TODO: Rearchitect to generalize for the n-dimensional case

    upper_grid_bound = lower_grid_bound + grid_shape

    # Parameterize our direction vector so that, when t == 1.0, we have reached our destination.
    direction = destination - ray_origin
    t_final = 1.0

    # Find the origin of the ray with respect to the lower left of our grid.
    relative_origin = ray_origin - lower_grid_bound

    # Calculate the "times" at which the ray first crosses each voxel index.
    if direction[0] == 0:
        # If the ray does not change in the Y direction, then check if
        # the Y coordinate of the ray's origin (and therefore every
        # other point along the ray) actually lies within the
        # boundaries of the grid. If not, then we can end our algorithm
        # early because the ray does not ever intersect the grid.
        # Otherwise, set our current y index appropriately.
        if (relative_origin[0] < 0) or (relative_origin[0] > grid_shape[0]):  # If outside the boundaries
            return # Stop

        y = int(np.floor(relative_origin[0]))

        step_y = 0
        t_max_y = float("inf")
        t_delta_y = float("inf")

    else:
        if direction[0] > 0:
            step_y = 1
            next_y_index = int(np.max([1, np.ceil(relative_origin[0])]))

        else:   # (direction[0] < 0, but not == 0)
            step_y = -1
            next_y_index = int(np.min([grid_shape[0] - 1, np.floor(relative_origin[0])]))

        # [Check comment] If the relative origin is equal to an index value, then move to the next index.
        if next_y_index == relative_origin[0]:
            next_y_index += step_y

        t_max_y = (next_y_index - relative_origin[0]) / direction[0]
        t_delta_y = 1.0 / direction[0]
        y = next_y_index - step_y

    if direction[1] == 0:
        if (relative_origin[1] < 0) or (relative_origin[1] > grid_shape[1]):
            return

        x = int(np.floor(relative_origin[1]))

        step_x = 0
        t_max_x = float("inf")
        t_delta_x = float("inf")

    else:
        if direction[1] > 0:
            step_x = 1
            next_x_index = int(np.max([1, np.ceil(relative_origin[1])]))
        else:   # (direction[1] < 0, but not == 0)
            step_x = -1
            next_x_index = int(np.min([grid_shape[1] - 1, np.floor(relative_origin[1])]))

        if next_x_index == relative_origin[1]:
            next_x_index += step_x

        t_max_x = (next_x_index - relative_origin[1]) / direction[1]
        t_delta_x = 1.0 / direction[1]
        x = next_x_index - step_x

    yield y, x  # Yield the first point.

    # While the ray is still in the grid and we have not reached the goal...
    while ((t_max_x < upper_grid_bound[1]) and      # This condition appears to be incorrect. Time != space...
           (t_max_y < upper_grid_bound[0]) and
           ((t_max_x <= t_final) or (t_max_y <= t_final))):

        if t_max_x < t_max_y:
            t_max_x += t_delta_x
            x += step_x
        elif t_max_y < t_max_x:
            t_max_y += t_delta_y
            y += step_y
        else:
            # In the case that we cross over a vertex, only include the
            # diagonal voxels that intersect with the ray.
            t_max_x += t_delta_x
            t_max_y += t_delta_y
            x += step_x
            y += step_y

        yield y, x


if __name__ == '__main__':
    origin = [0, 3]
    destination = [3, 0]
    grid_shape = (7, 7)
    # grid_lower_bound = [0, 0]

    points = fast_voxel_traversal(origin, destination, grid_shape)

    for point in points:
        print(point, end=" ")
    print()  # Newline
