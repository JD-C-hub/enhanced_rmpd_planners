import numpy as np
from enhanced_rmpd_planners.planners import RMPDPlanner


class TestPlanner(RMPDPlanner):
    """
    This is an example implementation of an RMPD planner. As shown here,
    it is easy to integrate the RMPDPlanner for use with other projects.

    This particular implementation for this test script assumes that 
    the map it receives (through the constructor, in this case) is a 
    two-dimensional array of booleans, wherein True represents an 
    obstacle and False free space. This is shown in the following 
    implementation of `in_collision()`.
    """
    def __init__(self, max_recursion_depth: int, planner_map: np.ndarray, K=1.0, sampling_attempts=10000):
        self.planner_map = planner_map
        super().__init__(max_recursion_depth, planner_map.shape, K, sampling_attempts)

    def in_collision(self, point: np.ndarray) -> bool:
        y, x = np.floor(point).astype(int)

        if not ((0 <= y < self.map_shape[0]) and 
                (0 <= x < self.map_shape[1])):
            return True
        
        return bool(self.planner_map[y, x])


def main():
    # Test map; Here, we will use True to indicate an obstacle and 
    # False to indicate free space. In this example, the map is a 5x5 
    # grid with a single obstacle in its center.
    test_map = np.array(
        [
            [False, False, False, False, False],
            [False, False, False, False, False],
            [False, False, True,  False, False],
            [False, False, False, False, False],
            [False, False, False, False, False]
         ],
        dtype=bool
    )

    p = TestPlanner(100, test_map)

    # Check some points to see if they are in collision. In our case, 
    # our planner object `p` that uses a discrete map can handle floating
    # point numbers because they are converted to integers in the 
    # method `in_collision()`.
    test_point_1 = np.array([0.3, 2.5])
    test_point_2 = np.array([2.7, 2.5])

    print(f"Test point 1 is in collision: {p.in_collision(test_point_1)}")
    print(f"Test point 2 is in collision: {p.in_collision(test_point_2)}")

    # Get a random sample from our Gaussian free-state sampler, 
    # centered around the obstacle.
    rand_point = p.GaussianFreeStateSampler([2.5, 2.5], 0.2)
    print(f"Random point around obstacle: {rand_point}")

    # Set our start and goal points to be separated by the one obstacle
    # in the center of the map. The first corrdinate corresponds to the 
    # row, the second to the column. 
    ps = np.array([2.5, 0])
    pg = np.array([2.5, 4.5])

    # Plan a path between start and finish. A list of points is returned.
    path_result = p.plan(ps, pg, "rmpd")
    
    print(f"Success: {(path_result is not None)}")
    print(f"Plan: {path_result}")


if __name__ == '__main__':
    main()
