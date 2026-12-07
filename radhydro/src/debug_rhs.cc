// throwaway debug program: where does the perturbation grow?
#include <hyperforest/connectivity.h>
#include <radhydro/fluid_solver.h>
#include <radhydro/geometry.h>
#include <radhydro/problems.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
using namespace radhydro;
int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int level = 7, ntrees = 1;
  for (int i = 1; i < argc; ++i)
  {
    const std::string s(argv[i]);
    if (s.rfind("level=", 0) == 0) level = std::atoi(s.substr(6).c_str());
    if (s.rfind("trees=", 0) == 0) ntrees = std::atoi(s.substr(6).c_str());
  }
  {
    auto P = make_problem<2>("entropy_wave", false, 1.4);
    P.level = level;
    P.trees[0] = ntrees;
    auto conn = std::make_shared<hyperforest::Connectivity<2>>(
      hyperforest::Connectivity<2>::brick(P.trees, P.periodic));
    auto geo = BoxGeometry<2>::brick(P.trees, P.lo, P.hi);
    FluidSolver<2>::Options opt;
    opt.initial_level = P.level; opt.second_order = true; opt.limiter_theta = 1.5;
    auto eos = std::make_shared<IdealGas>(1.4);
    FluidSolver<2> s(MPI_COMM_WORLD, conn, geo, opt, eos);
    s.initialize(P.ic);
    double t = 0;
    for (int step = 1; step <= 200; ++step)
    {
      const double dt = s.compute_dt();
      s.step(dt);
      t += dt;
      double W[4];
      double worst = 0; int32_t wi = -1;
      for (int32_t i = 0; i < s.n_local(); ++i)
      {
        s.primitives(i, W);
        const double dev = std::abs(W[3] - 1.0) + std::abs(W[1] - 1.0) + std::abs(W[2]);
        if (dev > worst) { worst = dev; wi = i; }
      }
      if (step % 10 == 0 || worst > 1e-3)
      {
        const auto x = geo.center(s.forest().local_cell(wi));
        std::printf("step %3d t=%.5f max dev=%.3e at leaf %d x=(%g,%g)\n", step, t, worst, wi, x[0], x[1]);
      }
      if (worst > 1e-2) break;
    }
  }
  MPI_Finalize();
  return 0;
}
