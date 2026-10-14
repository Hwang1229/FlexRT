// unit square with a circular hole, unstructured quadrilaterals
SetFactory("OpenCASCADE");
Rectangle(1) = {0, 0, 0, 1, 1};
Disk(2) = {0.55, 0.45, 0, 0.2, 0.2};
BooleanDifference(3) = {Surface{1}; Delete;}{Surface{2}; Delete;};
Mesh.MeshSizeMin = 0.08;
Mesh.MeshSizeMax = 0.08;
Mesh.Algorithm = 8;
Mesh.RecombineAll = 1;
Mesh.RecombinationAlgorithm = 1;
Physical Surface(1) = {3};
Physical Curve(1) = Curve{:};
