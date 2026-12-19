# Enhanced RMPD Planners #

## Introduction ##
This project implements the 
[Recursive Midpoint Displacement algorithm](https://engineering.purdue.edu/RVL/Publications/LiManerikarKak_RMPD_PathPlanning_2018.pdf)
for real-time autonomous path planning and four enhancements to it. The
implementations of the algorithms are placed in 
`./enhanced_rmpd_planners/planners.py`. The planning algorithms 
themselves also depend on an algorithm called Fast Voxel Traversal, 
which was proposed in 
[this paper](https://www.researchgate.net/publication/2611491_A_Fast_Voxel_Traversal_Algorithm_for_Ray_Tracing)
and is implemented in `./enhanced_rmpd_planners/voxel_traversal.py`. 
Code from 
[this repository](https://github.com/cgyurgyik/fast-voxel-traversal-algorithm/)
was used as a reference when writing this project's implementation of 
Fast Voxel Traversal.

## Using This Project ##
The planning algorithms are implemented in a class called 
`RMPDPlanner`. To use the algorithms with your own code, simply extend 
the class to include a custom implementation of the method 
`in_collision()`. An example of extending the class and with a custom 
implementation is placed in `./test/main_test.py`.

If you would like to add planning algorithms to `RMPDPlanner`, feel 
free to add them in extensions. In your extensions, you may optionally
choose to add the new algorithm to the dictionary contained in the 
member variable `algorithms` to allow users to easily select the 
algorithm in other code.
