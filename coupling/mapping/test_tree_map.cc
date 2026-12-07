// Tests of the tree mapping between the fluid forest and the transport
// forest:
//   (a) every pair of the map is an exact nesting of two cells of the same
//       brick, with the measure of the intersection, and the pairs of a
//       group cover its box;
//   (b) the conservative transfer: a constant field is reproduced bitwise
//       (material) and to round off (radiation), a linear field to round
//       off, with r-weighted volumes.
// Run with any number of MPI ranks: mpirun -np 1/2/3 test_tree_map
#include "test_common.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace coupling;
using namespace test;

#define CHECK(cond, msg)                                                             \
  do                                                                                 \
    {                                                                                \
      if (!(cond))                                                                   \
        {                                                                            \
          ++n_failed;                                                                \
          if (n_failed < 20)                                                         \
            std::printf("FAILED (rank %d): %s [%s]\n", rank, msg, #cond);            \
        }                                                                            \
    }                                                                                \
  while (0)

static double max_abs(double v)
{
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return v;
}
static double min_abs(double v)
{
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  return v;
}

template <int D, int SD>
static void run_case(const char *name, const SpatialBrick<SD> &brick,
                     const std::array<int, D - SD> &n_ang,
                     const std::array<bool, D - SD> &periodic, const int lf, const int lt,
                     const int rf, const int rt, const int pct, const bool balance,
                     const int mode)
{
  const bool     coherent = mode != 0; // the spatial boxes of the leaves tile the space
  Problem<D, SD> p(brick, n_ang, periodic, lf, lt, rf, rt, pct, balance, mode);
  Exchange<D, SD> ex(*p.fluid, *p.transport, p.index, brick);
  const std::int32_t nf = p.fluid->n_local(), nt = p.transport->n_local();

  // ------------------------------------------------------------- (a)
  const auto &tp  = ex.transport_overlaps();
  const auto &tpt = ex.transport_overlap_ptr();
  const auto &tl  = ex.transport_overlap_leaf();
  std::int64_t bad_nest = 0, bad_vol = 0, bad_cover = 0, bad_fcover = 0;
  std::int64_t n_in = 0, n_out = 0;
  for (int g = 0; g < ex.n_groups(); ++g)
    {
      const auto  &gc  = ex.group_cell(g);
      const double gv  = ex.group_volume(g);
      double       sum = 0;
      for (std::int32_t k = tpt[g]; k < tpt[g + 1]; ++k)
        {
          const auto &L  = tl[k];
          const bool  in = L.contains(gc); // the box lies in the fluid leaf
          if (in != (tp[k].kind == Overlap::transport_in_fluid))
            ++bad_nest;
          if (!in && !gc.contains(L))
            ++bad_nest;
          if (tp[k].volume != (in ? gv : volume(brick, brick.box(L))))
            ++bad_vol;
          (in ? n_in : n_out) += 1;
          sum += tp[k].volume;
        }
      // the fluid leaves tile the box of a group, so their measures add up
      // to the measure of the box
      if (std::abs(sum - gv) > 1e-13 * gv)
        ++bad_cover;
    }

  const auto &fp  = ex.fluid_overlaps();
  const auto &fpt = ex.fluid_overlap_ptr();
  const auto &fg  = ex.fluid_overlap_group();
  double       cov_max = 0, cov_min = 1e300;
  std::vector<double> cov(nf, 0.0);
  for (std::int32_t f = 0; f < nf; ++f)
    {
      const auto  &L   = p.fluid->local_cell(f);
      const double fv  = volume(brick, brick.box(L));
      double       sum = 0;
      for (std::int32_t k = fpt[f]; k < fpt[f + 1]; ++k)
        {
          const bool in = L.contains(fg[k]);
          if (in != (fp[k].kind == Overlap::transport_in_fluid))
            ++bad_nest;
          if (!in && !fg[k].contains(L))
            ++bad_nest;
          if (fp[k].volume != (in ? volume(brick, brick.box(fg[k])) : fv))
            ++bad_vol;
          sum += fp[k].volume;
        }
      // the boxes of the groups meeting a fluid leaf cover it at least
      // once; they cover it exactly once when they tile the space and the
      // leaves of a box are all on one rank, and more than once when the
      // leaves of one box sit on several ranks (one group per rank) or when
      // the directions are refined to different levels
      cov[f]  = sum / fv;
      cov_max = std::max(cov_max, cov[f]);
      cov_min = std::min(cov_min, cov[f]);
      if (cov[f] < 1.0 - 1e-13)
        ++bad_fcover;
    }

  // ------------------------------------------------------------- (b)
  const double c0 = 3.25;
  std::vector<MaterialCell> fin(nf, MaterialCell{c0, c0, c0, c0});
  std::vector<MaterialCell> tout;
  ex.exchange_material(fin, tout);
  double err_const = 0;
  for (const auto &c : tout)
    err_const = std::max(err_const, std::max(std::abs(c.rho - c0), std::abs(c.T - c0)));

  // linear field: the exact cell average of f = a + b r + c z over the
  // r-weighted measure is a + b mean_r + c z_c
  const double a[4] = {1.0, -2.0, 0.5, 3.0};
  const double b[4] = {2.0, 0.75, -1.5, 1.25};
  const double c[4] = {-0.5, 1.5, 2.0, -1.0};
  const auto   field = [&](const int k, const Box<SD> &bx) {
    return a[k] + b[k] * mean_r(brick, bx) + c[k] * 0.5 * (bx.lo[1] + bx.hi[1]);
  };

  // fluid -> transport: the value of a group is the volume weighted
  // average of the fluid leaves it covers, which is the average of f over
  // its box when the box is coarser than the fluid leaves, and the value
  // of the leaf containing it otherwise
  for (std::int32_t f = 0; f < nf; ++f)
    {
      const Box<SD> bx = brick.box(p.fluid->local_cell(f));
      fin[f]           = MaterialCell{field(0, bx), field(1, bx), field(2, bx), field(3, bx)};
    }
  ex.exchange_material(fin, tout);
  double err_lin = 0;
  for (int g = 0; g < ex.n_groups(); ++g)
    {
      const auto &v = tout[first_leaf_of_group<D, SD>(ex, nt)[g]];
      const double got[4] = {v.rho, v.T, v.cv, v.Z};
      const bool   inject = tpt[g + 1] - tpt[g] == 1 &&
                          tp[tpt[g]].kind == Overlap::transport_in_fluid;
      const Box<SD> bx = brick.box(ex.group_cell(g));
      for (int k = 0; k < 4; ++k)
        {
          const double want = inject ? field(k, brick.box(tl[tpt[g]])) : field(k, bx);
          err_lin           = std::max(err_lin, std::abs(got[k] - want));
        }
    }
  err_lin   = max_abs(err_lin);
  err_const = max_abs(err_const);

  // transport -> fluid: a fluid leaf receives the sum over the groups
  // covering it of (measure of the intersection / measure of the leaf)
  // times the sum of the leaves of the group. The check needs the sums of
  // the remote groups, so it is done on one rank; the other ranks are
  // checked against it by the bitwise checksums of test_exchange.
  double err_rad_const = 0, err_rad_lin = 0, err_rad_analytic = 0;
  if (np == 1)
    {
      const auto                 first = first_leaf_of_group<D, SD>(ex, nt);
      std::vector<RadiationCell> tin(nt, RadiationCell{0.0, 0.0, {{0.0, 0.0}}});
      std::vector<RadiationCell> fout;
      for (int g = 0; g < ex.n_groups(); ++g)
        tin[first[g]] = RadiationCell{c0, c0, {{c0, c0}}};
      ex.exchange_radiation(tin, fout);
      for (std::int32_t f = 0; f < nf; ++f)
        err_rad_const = std::max(err_rad_const, std::abs(fout[f].q - c0 * cov[f]));

      for (int g = 0; g < ex.n_groups(); ++g)
        {
          const Box<SD> bx = brick.box(ex.group_cell(g));
          tin[first[g]] = RadiationCell{field(0, bx), field(1, bx),
                                        {{field(2, bx), field(3, bx)}}};
        }
      ex.exchange_radiation(tin, fout);
      for (std::int32_t f = 0; f < nf; ++f)
        {
          const Box<SD> bx    = brick.box(p.fluid->local_cell(f));
          double        want[4] = {0, 0, 0, 0};
          bool          restrict = true; // every box lies in the leaf
          for (std::int32_t k = fpt[f]; k < fpt[f + 1]; ++k)
            {
              const double om = fp[k].volume / volume(brick, bx);
              const Box<SD> gb = brick.box(fg[k]);
              want[0] += om * field(0, gb);
              want[1] += om * field(1, gb);
              want[2] += om * field(2, gb);
              want[3] += om * field(3, gb);
              restrict = restrict && fp[k].kind == Overlap::transport_in_fluid;
            }
          // the average of f over the leaf is what the leaf receives only when
          // its boxes tile it exactly once
          restrict = restrict && std::abs(cov[f] - 1.0) < 1e-12;
          const double got[4] = {fout[f].q, fout[f].energy_density, fout[f].flux[0],
                                 fout[f].flux[1]};
          for (int k = 0; k < 4; ++k)
            {
              err_rad_lin = std::max(err_rad_lin, std::abs(got[k] - want[k]));
              if (restrict)
                err_rad_analytic = std::max(err_rad_analytic, std::abs(got[k] - field(k, bx)));
            }
        }
    }

  CHECK(bad_nest == 0, "a pair is not a nesting of two cells of the brick");
  CHECK(bad_vol == 0, "the measure of an intersection is wrong");
  CHECK(bad_cover == 0, "the pairs of a group do not cover its box");
  CHECK(bad_fcover == 0, "the boxes of the groups of a fluid leaf do not cover it");
  CHECK(err_const == 0.0, "material: a constant field is not reproduced bitwise");
  CHECK(err_lin < 1e-13, "material: a linear field is not reproduced to round off");
  if (np == 1)
    {
      CHECK(err_rad_const < 1e-13, "radiation: a constant group sum is not reproduced");
      CHECK(err_rad_lin < 1e-13, "radiation: the restriction is wrong");
      CHECK(err_rad_analytic < 1e-13, "radiation: a linear field is not reproduced");
    }

  std::int64_t red[4] = {bad_nest, bad_vol, bad_cover, bad_fcover};
  MPI_Allreduce(MPI_IN_PLACE, red, 4, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  std::int64_t nin = n_in, nout = n_out;
  MPI_Allreduce(MPI_IN_PLACE, &nin, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &nout, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  const auto &st = ex.stats();
  std::int64_t gs[4] = {st.groups, st.overlaps, st.fluid_leaves, st.transport_leaves};
  MPI_Allreduce(MPI_IN_PLACE, gs, 4, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  cov_max = max_abs(cov_max);
  cov_min = min_abs(cov_min);
  if (rank == 0)
    std::printf("%-30s D=%d %s\n"
                "    fluid leaves %lld, transport leaves %lld, groups %lld, pairs %lld "
                "(box in leaf %lld, leaf in box %lld)\n"
                "    coverage of a fluid leaf: min %.4f max %.4f; nesting errors %lld, "
                "measure errors %lld, cover errors %lld + %lld\n"
                "    material: constant %.3e (bitwise), linear %.3e\n",
                name, D, coherent ? "coherent" : "overlapping boxes", (long long)gs[2],
                (long long)gs[3], (long long)gs[0], (long long)gs[1], (long long)nin,
                (long long)nout, cov_min, cov_max, (long long)red[0], (long long)red[1],
                (long long)red[2], (long long)red[3], err_const, err_lin);
  if (np == 1 && rank == 0)
    std::printf("    radiation (np=1 only): constant group sum %.3e, restriction %.3e, "
                "linear field %.3e\n",
                err_rad_const, err_rad_lin, err_rad_analytic);
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  Brick b;
  b.trees        = {{2, 1}};
  b.lo           = {{0.0, 0.0}};
  b.hi           = {{1.0, 1.0}};
  b.axisymmetric = true;
  const SpatialBrick<2> axisym = spatial_brick(b);

  b.trees = {{2, 2}};
  const SpatialBrick<2> axisym4 = spatial_brick(b);

  b.trees        = {{1, 2}};
  b.axisymmetric = false;
  const SpatialBrick<2> cart = spatial_brick(b);

  run_case<4, 2>("axisym 2x1, fluid fine", axisym, {{2, 2}}, {{true, true}}, 3, 1, 2, 1, 30, false,
                 1);
  run_case<4, 2>("axisym 2x1, focus", axisym, {{2, 2}}, {{true, true}}, 1, 1, 4, 4, 30, false, 2);
  run_case<4, 2>("axisym 2x2, transport fine", axisym4, {{2, 1}}, {{true, false}}, 1, 2, 1, 3, 35,
                 false, 1);
  run_case<4, 2>("axisym 2x2, balanced", axisym4, {{1, 2}}, {{false, true}}, 2, 2, 2, 2, 40, true,
                 1);
  run_case<4, 2>("axisym 2x2, directions apart", axisym4, {{2, 2}}, {{true, true}}, 2, 2, 2, 3, 35,
                 false, 0);
  run_case<4, 2>("cartesian 1x2, focus", cart, {{2, 2}}, {{true, true}}, 1, 2, 3, 2, 30, false, 2);
  // the same mapping for a five-dimensional phase space (2 space + 3 angles)
  run_case<5, 2>("axisym 2x2, D=5", axisym4, {{2, 1, 2}}, {{true, false, true}}, 2, 1, 2, 2, 30,
                 false, 1);

  if (rank == 0)
    std::printf("test_tree_map: np=%d, %d failure(s)\n", np, n_failed);
  int failed = n_failed;
  MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return failed == 0 ? 0 : 1;
}
