import numpy as np
from numpy.typing import ArrayLike
from enhanced_rmpd_planners.voxel_traversal import traverse_between_points


class RMPDPlanner:
    def __init__(self, max_recursion_depth: int, map_shape: ArrayLike, K=1.0, sampling_attempts=10000):
        """
        :param max_recursion_depth: Maximum depth of recursion allowed before failure.
        :param map_shape: The shape of the map in which the planner will plan.
        :param K: Proportionality constant for calculating the standard
         deviation for the Gaussian free-state sampler
        """
        self.rng = np.random.default_rng()  # Random number generator for the Gaussian free-state sampler

        self.max_recursion_depth = max_recursion_depth
        self.map_shape = map_shape
        self.K = K
        self.max_sampling_attempts = sampling_attempts

        self.algorithms = {
            "rmpd": self.RMPD,
            "enhanced_rmpd": self.EnhancedRMPD,
            "enhanced_rmpd_2": self.EnhancedRMPD2,
            "enhanced_rmpd_3": self.EnhancedRMPD3,
            "enhanced_rmpd_4": self.EnhancedRMPD4
        }

    def in_collision(self, point: np.ndarray) -> bool:
        raise NotImplementedError()
    
    def GaussianFreeStateSampler(self, center, std_dev) -> np.ndarray | None:
        """
        :param center:
        :param std_dev: Can be a scalar or an array equaling the shape of `center`
        :return:
        """
        attempts = 0

        while True:
            # Count our attempts if required.
            if self.max_sampling_attempts is not None:
                if attempts >= self.max_sampling_attempts:
                    return None
                attempts += 1

            current_point = np.array(self.rng.normal(center, std_dev))
            if not self.in_collision(current_point):
                return current_point

    def line_segment_in_collision(self, ps, pg) -> bool:
        cells = traverse_between_points(ps, pg, self.map_shape)

        for cell in cells:
            if self.in_collision(cell):
                return True
        return False

    def plan(self, ps: np.ndarray, pg: np.ndarray, algorithm: str) -> list[np.ndarray]:
        theta = [ps]

        success = self.algorithms[algorithm](theta, ps, pg)

        if success:
            return theta
        return None

    def RMPD(self, theta: list, ps: np.ndarray, pg: np.ndarray, current_depth=0) -> bool:
        if self.in_collision(ps) or self.in_collision(pg) or (current_depth >= self.max_recursion_depth):
            return False

        if self.line_segment_in_collision(ps, pg):
            pm = (ps + pg) / 2
            if self.in_collision(pm):
                sigma = np.linalg.norm(ps - pg) * self.K
                pf = self.GaussianFreeStateSampler(pm, sigma)

                if pf is None:
                    return False  # We failed to find a suitable detour.

            else:
                pf = pm
            return self.RMPD(theta, ps, pf, current_depth + 1) and self.RMPD(theta, pf, pg, current_depth + 1)

        else:
            theta.append(pg)
            return True

    ### Enhancement 1 ###
    def GetObstacleBoundaries(self, ps, pg) -> tuple | None:
        forward_traversal = traverse_between_points(ps, pg, self.map_shape)
        reverse_traversal = traverse_between_points(pg, ps, self.map_shape)

        # Traverse forward first.
        for cell in forward_traversal:
            if self.in_collision(cell):
                first_boundary = cell
                break
        else:
            # If we have not found an obstacle, then we know that the
            # line segment is clear. Therefore, there are no boundaries
            # for a non-existent obstacle obstructing the path.
            return None

        for cell in reverse_traversal:
            if self.in_collision(cell):
                second_boundary = cell
                # At this point, we should be guaranteed to find a second
                # boundary of the obstacle that we encountered in the first
                # loop, so we should always break here.
                break
        else:
            raise ValueError(f"Second boundary not found for obstacle with first boundary: {first_boundary}")

        return first_boundary, second_boundary

    def EnhancedRMPD(self, theta: list, ps: np.ndarray, pg: np.ndarray, current_depth=0) -> bool:
        if self.in_collision(ps) or self.in_collision(pg) or (current_depth >= self.max_recursion_depth):
            return False

        boundaries = self.GetObstacleBoundaries(ps, pg) # `None` if the line segment is not in collision
        if boundaries is not None:
            pb1 = np.array(boundaries[0])
            pb2 = np.array(boundaries[1])
            pm = (pb1 + pb2) / 2
            sigma = np.linalg.norm(ps - pg) * self.K
            pf = self.GaussianFreeStateSampler(pm, sigma)

            if pf is None:
                return False

            return self.EnhancedRMPD(theta, ps, pf, current_depth + 1) and self.EnhancedRMPD(theta, pf, pg, current_depth + 1)
        else:
            theta.append(pg)
            return True

    ### Enhancement 2 ###
    def EnhancedRMPD2(self, theta: list, ps: np.ndarray, pg: np.ndarray, current_depth=0) -> bool:
        if self.in_collision(ps) or self.in_collision(pg) or (current_depth >= self.max_recursion_depth):
            return False

        boundaries = self.GetObstacleBoundaries(ps, pg) # `None` if the line segment is not in collision
        if boundaries is not None:
            pb1 = np.array(boundaries[0])
            pb2 = np.array(boundaries[1])
            pm = (pb1 + pb2) / 2
            sigma = np.linalg.norm(pb1 - pb2) * self.K  # Proportional to the boundaries of the obstacle
            pf = self.GaussianFreeStateSampler(pm, sigma)

            if pf is None:
                return False

            return self.EnhancedRMPD(theta, ps, pf, current_depth + 1) and self.EnhancedRMPD(theta, pf, pg, current_depth + 1)
        else:
            theta.append(pg)
            return True

    ### Enhancement 3 ###
    def GetObstacleBoundaries3(self, ps, pg) -> tuple | None:
        forward_traversal = traverse_between_points(ps, pg, self.map_shape)

        state = 0
        for cell in forward_traversal:
            if state == 0:
                # Look for the first boundary.
                if self.in_collision(cell):
                    first_boundary = cell
                    state = 1
            else:
                # Look for the second boundary.
                if not self.in_collision(cell):
                    second_boundary = cell
                    return first_boundary, second_boundary
        else:
            if state == 1:
                raise ValueError(f"Second boundary not found for obstacle with first boundary: {first_boundary}")

        return None # No boundaries found.

    def EnhancedRMPD3(self, theta: list, ps: np.ndarray, pg: np.ndarray, current_depth=0) -> bool:
        if self.in_collision(ps) or self.in_collision(pg) or (current_depth >= self.max_recursion_depth):
            return False

        boundaries = self.GetObstacleBoundaries3(ps, pg) # `None` if the line segment is not in collision
        if boundaries is not None:
            pb1 = np.array(boundaries[0])
            pb2 = np.array(boundaries[1])
            pm = (pb1 + pb2) / 2
            sigma = np.linalg.norm(pb1 - pb2) * self.K  # Proportional to the boundaries of the obstacle
            pf = self.GaussianFreeStateSampler(pm, sigma)

            if pf is None:
                return False

            return self.EnhancedRMPD(theta, ps, pf, current_depth + 1) and self.EnhancedRMPD(theta, pf, pg, current_depth + 1)
        else:
            theta.append(pg)
            return True

    ### Enhancement 4 ###
    def EnhancedRMPD4(self, theta: list, ps: np.ndarray, pg: np.ndarray, current_depth=0) -> bool:
        if self.in_collision(ps) or self.in_collision(pg) or (current_depth >= self.max_recursion_depth):
            return False

        boundaries = self.GetObstacleBoundaries3(ps, pg) # `None` if the line segment is not in collision
        if boundaries is not None:
            pb1 = np.array(boundaries[0])
            pb2 = np.array(boundaries[1])
            pm = (pb1 + pb2) / 2
            sigma = np.linalg.norm(ps - pg) * self.K  # Proportional to the boundaries of the obstacle
            pf = self.GaussianFreeStateSampler(pm, sigma)

            if pf is None:
                return False

            return self.EnhancedRMPD(theta, ps, pf, current_depth + 1) and self.EnhancedRMPD(theta, pf, pg, current_depth + 1)
        else:
            theta.append(pg)
            return True
