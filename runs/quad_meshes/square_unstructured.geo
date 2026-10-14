// unit square, genuinely unstructured quadrilaterals: Delaunay + Blossom
// recombination with a mesh-size gradient (fine near (0,0), coarse near (1,1))
SetFactory("OpenCASCADE");
Rectangle(1) = {0, 0, 0, 1, 1};
Field[1] = MathEval;
Field[1].F = "0.05 + 0.12 * (x + y) / 2";
Background Field = 1;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.Algorithm = 5;
Mesh.RecombineAll = 1;
Mesh.RecombinationAlgorithm = 1;
Physical Surface(1) = {1};
Physical Curve(1) = {1, 2, 3, 4};
