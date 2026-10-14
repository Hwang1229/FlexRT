// Parabolic reflector of Wang, Abedi, Mudaliar, JQSRT 309 (2023) 108647,
// Sec. 4.2 (focal distance 1/3, width 2, depth 3/4), shifted up by 1/4 so
// that the opening is the line y = 1 (boundary id 3 in rte_phase_space):
// mirror y = 1/4 + 3/4 x^2, |x| <= 1, focus (0, 7/12). The mirror is the
// polygon through N + 1 points of the parabola (N even: the vertex is a
// node), one mesh segment per chord, so the coarse mesh reproduces it.
// gmsh -2 -format msh22 parabola.geo -o parabola.msh
N  = 64;
lc = 0.075;
For i In {0:N}
  x = -1 + 2 * i / N;
  Point(i + 1) = {x, 0.25 + 0.75 * x * x, 0, lc};
EndFor
For i In {1:N}
  Line(i) = {i, i + 1};
EndFor
Line(N + 1) = {N + 1, 1}; // opening, from (1, 1) to (-1, 1)
Curve Loop(1) = {1:N + 1};
Plane Surface(1) = {1};
Transfinite Curve{1:N} = 2;
Transfinite Curve{N + 1} = 27;
Physical Curve("mirror", 4) = {1:N};
Physical Curve("opening", 3) = {N + 1};
Physical Surface("reflector", 0) = {1};
Mesh.Algorithm = 8;            // frontal-Delaunay for quads
Mesh.RecombinationAlgorithm = 1; // blossom
Mesh.RecombineAll = 1;
Mesh.Smoothing = 20;
